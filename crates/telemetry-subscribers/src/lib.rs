// Copyright (c) Mysten Labs, Inc.
// SPDX-License-Identifier: Apache-2.0

use atomic_float::AtomicF64;
use crossterm::tty::IsTty;
use once_cell::sync::Lazy;
use opentelemetry::{
    Context, KeyValue,
    trace::{Link, SamplingResult, SpanKind, TraceId, TracerProvider as _},
};
use opentelemetry_otlp::WithExportConfig;
use opentelemetry_sdk::trace::Sampler;
use opentelemetry_sdk::{
    self, Resource, runtime,
    trace::{BatchSpanProcessor, ShouldSample, TracerProvider},
};
use span_latency_prom::PrometheusSpanLatencyLayer;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;
use std::{
    env,
    io::{Write, stderr},
    str::FromStr,
    sync::{Arc, Mutex, atomic::Ordering},
};
use tracing::dispatcher::DefaultGuard;
use tracing::metadata::LevelFilter;
use tracing::{Level, error, info};
use tracing_appender::non_blocking::{NonBlocking, WorkerGuard};
use tracing_error::ErrorLayer;
use tracing_subscriber::{
    EnvFilter, Layer, Registry, filter,
    filter::FilterExt,
    fmt::{self, format::Pretty},
    layer::SubscriberExt,
    reload,
};

use crate::file_exporter::{CachedOpenFile, FileExporter};
use crate::test_layer::TestLayer;

mod file_exporter;
pub mod span_latency_prom;
mod test_layer;

/// Global filter layer that rejects callsites above the configured levels at registration time.
///
/// Without this, per-layer filtering causes the Registry to return `Interest::always()` for
/// every callsite. That means trace-level `#[instrument]` spans are allocated in the slab,
/// have their per-layer filters walked, and are immediately discarded — all at significant cost.
/// The same applies to events below the env filter threshold.
///
/// By rejecting high-verbosity callsites globally, `Span::new` short-circuits to
/// `Span::none()` and event macros short-circuit before formatting arguments.
struct GlobalLevelFilter {
    max_span_level: LevelFilter,
    /// The maximum event level any layer will accept. Loaded from the EnvFilter's
    /// max_level_hint and updated via a shared atomic when the filter is reloaded.
    max_event_level: Arc<std::sync::atomic::AtomicU8>,
}

impl GlobalLevelFilter {
    fn load_max_event_level(&self) -> LevelFilter {
        level_filter_from_u8(self.max_event_level.load(Ordering::Relaxed))
    }

    fn exceeds_max_level(&self, metadata: &tracing::Metadata<'_>) -> bool {
        if metadata.is_span() {
            LevelFilter::from_level(*metadata.level()) > self.max_span_level
        } else {
            let max = self.load_max_event_level();
            !max.eq(&LevelFilter::OFF) && LevelFilter::from_level(*metadata.level()) > max
        }
    }
}

fn level_filter_to_u8(lf: LevelFilter) -> u8 {
    match lf {
        LevelFilter::OFF => 0,
        LevelFilter::ERROR => 1,
        LevelFilter::WARN => 2,
        LevelFilter::INFO => 3,
        LevelFilter::DEBUG => 4,
        LevelFilter::TRACE => 5,
    }
}

fn level_filter_from_u8(v: u8) -> LevelFilter {
    match v {
        0 => LevelFilter::OFF,
        1 => LevelFilter::ERROR,
        2 => LevelFilter::WARN,
        3 => LevelFilter::INFO,
        4 => LevelFilter::DEBUG,
        _ => LevelFilter::TRACE,
    }
}

impl<S: tracing::Subscriber> Layer<S> for GlobalLevelFilter {
    fn register_callsite(
        &self,
        metadata: &'static tracing::Metadata<'static>,
    ) -> tracing::subscriber::Interest {
        if self.exceeds_max_level(metadata) {
            tracing::subscriber::Interest::never()
        } else {
            // Return always() for passing callsites. The final interest will be
            // determined by the Registry (which returns sometimes() when per-layer
            // filters are present). We intentionally do NOT override enabled() —
            // doing so would add an extra check to every enabled() walk, which the
            // per-layer filters already handle. For dynamic env filter reloads,
            // rebuild_interest_cache() re-calls register_callsite with our updated
            // atomic max_event_level.
            tracing::subscriber::Interest::always()
        }
    }

    fn max_level_hint(&self) -> Option<LevelFilter> {
        let event = self.load_max_event_level();
        Some(std::cmp::max(self.max_span_level, event))
    }
}

/// Alias for a type-erased error type.
pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Output format for a per-target log route (see [`TelemetryConfig::log_targets`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LogFormat {
    /// Newline-delimited JSON.
    Json,
    /// Human-readable text — the same format as the normal console output. The default.
    #[default]
    Text,
}

/// A per-target output route: emit `target`'s logs in `format`, to `file` (or the
/// normal output stream when `file` is `None`). Configured via the `RUST_LOG_TARGETS`
/// env var, e.g. `graphql_request=json@/var/log/sui/graphql_request.log`.
#[derive(Clone, Debug)]
pub struct LogTarget {
    pub target: String,
    pub format: LogFormat,
    /// Daily-rolling file (like `RUST_LOG_FILE`); `None` routes to the normal stream.
    pub file: Option<String>,
}

/// Configuration for different logging/tracing options
/// ===
/// - json_log_output: Output JSON logs to stdout only.
/// - log_targets: Per-target output routing (format and/or file) via RUST_LOG_TARGETS.
/// - log_file: If defined, write output to a file starting with this name, ex app.log
/// - log_level: error/warn/info/debug/trace, defaults to info
#[derive(Default, Clone, Debug)]
pub struct TelemetryConfig {
    pub enable_otlp_tracing: bool,
    /// Enables Tokio Console debugging on port 6669
    pub tokio_console: bool,
    /// Output JSON logs.
    pub json_log_output: bool,
    /// If defined, write output to a file starting with this name, ex app.log
    pub log_file: Option<String>,
    /// Log level to set, defaults to info
    pub log_string: Option<String>,
    /// Span level - what level of spans should be created.  Note this is not same as logging level.
    /// If set to None, then defaults to INFO. Use LevelFilter::OFF to disable all spans.
    pub span_level: Option<LevelFilter>,
    /// Set a panic hook
    pub panic_hook: bool,
    /// Crash on panic
    pub crash_on_panic: bool,
    /// Optional Prometheus registry - if present, all enabled span latencies are measured
    pub prom_registry: Option<prometheus::Registry>,
    /// Disable the PrometheusSpanLatencyLayer even when a prom_registry is set.
    pub disable_span_latency: bool,
    pub sample_rate: f64,
    /// Add directive to include trace logs with provided target
    pub trace_target: Option<Vec<String>>,
    /// Print unadorned logs from the target on standard error if this is a tty
    pub user_info_target: Vec<String>,
    /// Per-target output routing (the `RUST_LOG_TARGETS` env var). Each entry sends a
    /// tracing target's logs to a chosen format (JSON or text) and/or a dedicated file,
    /// while everything else stays on the normal human-readable stream. Emission is
    /// still governed by the env filter (`RUST_LOG`); this only changes where/how the
    /// matching targets are written. Ignored when `json_log_output` is set.
    pub log_targets: Vec<LogTarget>,
    // Sets the subscriber created by this config to be the global default. Defaults to true if not set.
    pub set_global_default: bool,
    // Add error layer to capture trace spans. Defaults to false if not set.
    pub enable_error_layer: bool,
    // Capture output for tests. Defaults to false if not set.
    pub enable_test_layer: bool,
}

#[must_use]
#[allow(dead_code)]
pub struct TelemetryGuards {
    worker_guard: WorkerGuard,
    /// Flush guards for any per-target log files (`RUST_LOG_TARGETS`). Held so the
    /// background writer threads keep flushing until the guards are dropped.
    file_guards: Vec<WorkerGuard>,
    provider: Option<TracerProvider>,
    subscriber: Option<DefaultGuard>,
}

impl TelemetryGuards {
    fn new(
        config: TelemetryConfig,
        worker_guard: WorkerGuard,
        file_guards: Vec<WorkerGuard>,
        provider: Option<TracerProvider>,
        subscriber: Option<DefaultGuard>,
    ) -> Self {
        // Do not set the global config if subscriber is present because a global subscriber was not set.
        if subscriber.is_none() {
            set_global_telemetry_config(config);
        }
        Self {
            worker_guard,
            file_guards,
            provider,
            subscriber,
        }
    }
}

impl Drop for TelemetryGuards {
    fn drop(&mut self) {
        clear_global_telemetry_config();
    }
}

#[derive(Clone, Debug)]
pub struct FilterHandle {
    reload: reload::Handle<EnvFilter, Registry>,
    /// Shared with GlobalLevelFilter so that reloading the env filter also
    /// updates the global event-level gate.
    max_event_level: Option<Arc<std::sync::atomic::AtomicU8>>,
}

impl FilterHandle {
    pub fn update<S: AsRef<str>>(&self, directives: S) -> Result<(), BoxError> {
        let filter = EnvFilter::try_new(directives)?;
        if let Some(ref max_level) = self.max_event_level {
            let hint = filter.max_level_hint().unwrap_or(LevelFilter::TRACE);
            max_level.store(level_filter_to_u8(hint), Ordering::Relaxed);
        }
        self.reload.reload(filter)?;
        Ok(())
    }

    pub fn get(&self) -> Result<String, BoxError> {
        self.reload
            .with_current(|filter| filter.to_string())
            .map_err(Into::into)
    }
}

pub struct TracingHandle {
    log: FilterHandle,
    trace: Option<FilterHandle>,
    file_output: CachedOpenFile,
    test_layer: Option<TestLayer>,
    sampler: SamplingFilter,
}

impl TracingHandle {
    pub fn update_log<S: AsRef<str>>(&self, directives: S) -> Result<(), BoxError> {
        self.log.update(directives)
    }

    pub fn get_log(&self) -> Result<String, BoxError> {
        self.log.get()
    }

    pub fn update_sampling_rate(&self, sample_rate: f64) {
        self.sampler.update_sampling_rate(sample_rate);
    }

    pub fn update_trace_file<S: AsRef<str>>(&self, trace_file: S) -> Result<(), BoxError> {
        let trace_path = PathBuf::from_str(trace_file.as_ref())?;
        self.file_output.update_path(trace_path)?;
        Ok(())
    }

    pub fn update_trace_filter<S: AsRef<str>>(
        &self,
        directives: S,
        duration: Duration,
    ) -> Result<(), BoxError> {
        if let Some(trace) = &self.trace {
            let res = trace.update(directives);
            // after duration is elapsed, reset to the env setting
            let trace = trace.clone();
            let trace_filter_env = env::var("TRACE_FILTER").unwrap_or_else(|_| "off".to_string());
            tokio::spawn(async move {
                tokio::time::sleep(duration).await;
                if let Err(e) = trace.update(trace_filter_env) {
                    error!("failed to reset trace filter: {}", e);
                }
            });
            res
        } else {
            info!("tracing not enabled, ignoring update");
            Ok(())
        }
    }

    pub fn clear_file_output(&self) {
        self.file_output.clear_path();
    }

    pub fn reset_trace(&self) {
        if let Some(trace) = &self.trace {
            let trace_filter_env = env::var("TRACE_FILTER").unwrap_or_else(|_| "off".to_string());
            if let Err(e) = trace.update(trace_filter_env) {
                error!("failed to reset trace filter: {}", e);
            }
        }
    }

    pub fn get_test_layer_events(&self) -> Vec<String> {
        self.test_layer
            .as_ref()
            .expect("test layer not enabled")
            .get_events()
    }
}

fn get_output(log_file: Option<String>) -> (NonBlocking, WorkerGuard) {
    if let Some(logfile_prefix) = log_file {
        let file_appender = tracing_appender::rolling::daily("", logfile_prefix);
        tracing_appender::non_blocking(file_appender)
    } else {
        tracing_appender::non_blocking(stderr())
    }
}

/// Open a per-target log file (`RUST_LOG_TARGETS`), pre-creating its parent directory.
/// Panics `init()` if the directory cannot be created, rather than silently routing the
/// target to the normal output stream.
fn open_target_file(path: &str) -> (NonBlocking, WorkerGuard) {
    if let Some(parent) = std::path::Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).unwrap_or_else(|e| {
            panic!("telemetry: cannot create directory for RUST_LOG_TARGETS file {path:?}: {e}")
        });
    }
    get_output(Some(path.to_owned()))
}

// NOTE: this function is copied from tracing's panic_hook example
fn set_panic_hook(crash_on_panic: bool) {
    let default_panic_handler = std::panic::take_hook();

    // Set a panic hook that records the panic as a `tracing` event at the
    // `ERROR` verbosity level.
    //
    // If we are currently in a span when the panic occurred, the logged event
    // will include the current span, allowing the context in which the panic
    // occurred to be recorded.
    std::panic::set_hook(Box::new(move |panic| {
        // If the panic has a source location, record it as structured fields.
        if let Some(location) = panic.location() {
            // On nightly Rust, where the `PanicInfo` type also exposes a
            // `message()` method returning just the message, we could record
            // just the message instead of the entire `fmt::Display`
            // implementation, avoiding the duplicated location
            tracing::error!(
                message = %panic,
                panic.file = location.file(),
                panic.line = location.line(),
                panic.column = location.column(),
            );
        } else {
            tracing::error!(message = %panic);
        }

        default_panic_handler(panic);

        // We're panicking so we can't do anything about the flush failing
        let _ = std::io::stderr().flush();
        let _ = std::io::stdout().flush();

        if crash_on_panic {
            // Kill the process
            std::process::exit(12);
        }
    }));
}

static GLOBAL_CONFIG: Lazy<Arc<Mutex<Option<TelemetryConfig>>>> =
    Lazy::new(|| Arc::new(Mutex::new(None)));

fn set_global_telemetry_config(config: TelemetryConfig) {
    let mut global_config = GLOBAL_CONFIG.lock().unwrap();
    assert!(global_config.is_none());
    *global_config = Some(config);
}

fn clear_global_telemetry_config() {
    let mut global_config = GLOBAL_CONFIG.lock().unwrap();
    *global_config = None;
}

pub fn get_global_telemetry_config() -> Option<TelemetryConfig> {
    let global_config = GLOBAL_CONFIG.lock().unwrap();
    global_config.clone()
}

/// True if `target` starts with one of `prefixes`. This is the raw-prefix rule that
/// `Targets`/`EnvFilter` (and therefore `RUST_LOG`) use to match target directives, so
/// e.g. `graphql` matches `graphql_request`. It must stay identical to the per-target
/// include `Targets` filters: a routed event is then excluded from the human-readable
/// layer exactly when it is emitted by its own layer, so each event appears once.
fn target_matches(prefixes: &[String], target: &str) -> bool {
    prefixes
        .iter()
        .any(|prefix| target.starts_with(prefix.as_str()))
}

/// Parse the `RUST_LOG_TARGETS` value: comma-separated `target[=format][@file]` entries.
/// `format` is `text` (the default) or `json`; `@file` routes the target to that file
/// (daily-rolling, like `RUST_LOG_FILE`) instead of the normal output stream.
///
/// Targets are matched by prefix (like `RUST_LOG`), so list disjoint targets — if two
/// entries share a prefix, the more general one's format/sink wins for the overlap. A
/// `@file`'s directory is created if missing; an uncreatable path panics `init()`.
fn parse_log_targets(spec: &str) -> Vec<LogTarget> {
    spec.split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(parse_log_target_entry)
        .collect()
}

fn parse_log_target_entry(entry: &str) -> LogTarget {
    // Split the file off first (on the first `@`, so file paths containing `=` are fine),
    // then split the optional `=format` off the remaining `target` head.
    let (head, file_part) = match entry.split_once('@') {
        Some((head, file_part)) => (head.trim(), Some(file_part.trim())),
        None => (entry.trim(), None),
    };
    let (target, format_part) = match head.split_once('=') {
        Some((target, format_part)) => (target.trim(), Some(format_part.trim())),
        None => (head, None),
    };

    // Default to text; only an explicit `json` selects JSON output. Anything else
    // (including an unknown token) falls back to text rather than failing init.
    let format = match format_part {
        Some(f) if f.eq_ignore_ascii_case("json") => LogFormat::Json,
        _ => LogFormat::Text,
    };
    let file = file_part.filter(|p| !p.is_empty()).map(|p| p.to_owned());

    LogTarget {
        target: target.to_owned(),
        format,
        file,
    }
}

impl TelemetryConfig {
    pub fn new() -> Self {
        Self {
            enable_otlp_tracing: false,
            tokio_console: false,
            json_log_output: false,
            log_file: None,
            log_string: None,
            span_level: None,
            panic_hook: true,
            crash_on_panic: false,
            prom_registry: None,
            disable_span_latency: false,
            sample_rate: 1.0,
            trace_target: None,
            user_info_target: Vec::new(),
            log_targets: Vec::new(),
            set_global_default: true,
            enable_error_layer: false,
            enable_test_layer: false,
        }
    }

    pub fn with_json(mut self) -> Self {
        self.json_log_output = true;
        self
    }

    pub fn with_log_level(mut self, log_string: &str) -> Self {
        self.log_string = Some(log_string.to_owned());
        self
    }

    pub fn with_span_level(mut self, span_level: Level) -> Self {
        self.span_level = Some(LevelFilter::from_level(span_level));
        self
    }

    pub fn with_log_file(mut self, filename: &str) -> Self {
        self.log_file = Some(filename.to_owned());
        self
    }

    pub fn with_prom_registry(mut self, registry: &prometheus::Registry) -> Self {
        self.prom_registry = Some(registry.clone());
        self
    }

    pub fn with_disable_span_latency(mut self, disable: bool) -> Self {
        self.disable_span_latency = disable;
        self
    }

    pub fn with_sample_rate(mut self, rate: f64) -> Self {
        self.sample_rate = rate;
        self
    }

    pub fn with_trace_target(mut self, target: &str) -> Self {
        match self.trace_target {
            Some(ref mut v) => v.push(target.to_owned()),
            None => self.trace_target = Some(vec![target.to_owned()]),
        };

        self
    }

    /// Adds `target` to the list of modules that will have their info & above logs printed
    /// unadorned to standard error (for non-json output)
    pub fn with_user_info_target(mut self, target: &str) -> Self {
        self.user_info_target.push(target.to_owned());
        self
    }

    /// Adds a `RUST_LOG_TARGETS`-style routing rule: emit `target`'s logs in `format`
    /// (JSON or text), to `file` (daily-rolling, like `RUST_LOG_FILE`) or the normal
    /// output stream when `file` is `None`. Whether the target's events are emitted at
    /// all is still governed by the env filter / `RUST_LOG`; this only changes where/how
    /// they are written. No-op when JSON output is enabled globally (`with_json`).
    pub fn with_log_target(mut self, target: &str, format: LogFormat, file: Option<&str>) -> Self {
        self.log_targets.push(LogTarget {
            target: target.to_owned(),
            format,
            file: file.map(|f| f.to_owned()),
        });
        self
    }

    pub fn with_set_global_default(mut self, set_global_default: bool) -> Self {
        self.set_global_default = set_global_default;
        self
    }

    pub fn with_enable_error_layer(mut self, enable_error_layer: bool) -> Self {
        self.enable_error_layer = enable_error_layer;
        self
    }

    pub fn with_enable_test_layer(mut self, enable_test_layer: bool) -> Self {
        self.enable_test_layer = enable_test_layer;
        self
    }

    pub fn with_env(mut self) -> Self {
        if env::var("CRASH_ON_PANIC").is_ok() {
            self.crash_on_panic = true
        }

        if env::var("TRACE_FILTER").is_ok() {
            self.enable_otlp_tracing = true
        }

        if env::var("RUST_LOG_JSON").is_ok() {
            self.json_log_output = true;
        }

        if let Ok(spec) = env::var("RUST_LOG_TARGETS") {
            self.log_targets = parse_log_targets(&spec);
        }

        if env::var("TOKIO_CONSOLE").is_ok() {
            self.tokio_console = true;
        }

        if let Ok(span_level) = env::var("TOKIO_SPAN_LEVEL") {
            self.span_level =
                Some(LevelFilter::from_str(&span_level).expect("Cannot parse TOKIO_SPAN_LEVEL"));
        }

        if let Ok(filepath) = env::var("RUST_LOG_FILE") {
            self.log_file = Some(filepath);
        }

        if let Ok(sample_rate) = env::var("SAMPLE_RATE") {
            self.sample_rate = sample_rate.parse().expect("Cannot parse SAMPLE_RATE");
        }

        if let Ok(enable_error_layer) = env::var("ENABLE_ERROR_LAYER") {
            self.enable_error_layer = enable_error_layer
                .parse()
                .expect("Cannot parse ENABLE_ERROR_LAYER");
        }

        self
    }

    pub fn init(self) -> (TelemetryGuards, TracingHandle) {
        let config = self;
        let config_clone = config.clone();

        // Setup an EnvFilter for filtering logging output layers.
        // NOTE: we don't want to use this to filter all layers.  That causes problems for layers with
        // different filtering needs, including tokio-console/console-subscriber, and it also doesn't
        // fit with the span creation needs for distributed tracing and other span-based tools.
        let mut directives = config.log_string.unwrap_or_else(|| "info".into());
        if let Some(targets) = config.trace_target {
            for target in targets {
                directives.push_str(&format!(",{}=trace", target));
            }
        }
        let env_filter =
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(directives));
        // When the test layer is enabled, it accepts events at any level without a
        // per-layer filter, so global event-level filtering would hide events the
        // test wants to capture. Disable it by pinning max_event_level to TRACE
        // (and skip propagating env filter reloads into it).
        let max_event_level_seed = if config.enable_test_layer {
            LevelFilter::TRACE
        } else {
            env_filter.max_level_hint().unwrap_or(LevelFilter::TRACE)
        };
        let max_event_level = Arc::new(std::sync::atomic::AtomicU8::new(level_filter_to_u8(
            max_event_level_seed,
        )));
        let (log_filter, reload_handle) = reload::Layer::new(env_filter);
        let log_filter_handle = FilterHandle {
            reload: reload_handle,
            max_event_level: if config.enable_test_layer {
                None
            } else {
                Some(max_event_level.clone())
            },
        };

        // Separate span level filter.
        // This is a dumb filter for now - allows all spans that are below a given level.
        // TODO: implement a sampling filter
        let span_level = config
            .span_level
            .unwrap_or(LevelFilter::from_level(Level::INFO));
        let span_filter = filter::filter_fn(move |metadata| {
            metadata.is_span() && LevelFilter::from_level(*metadata.level()) <= span_level
        });

        let mut layers = Vec::new();

        // tokio-console layer
        // Please see https://docs.rs/console-subscriber/latest/console_subscriber/struct.Builder.html#configuration
        // for environment vars/config options
        if config.tokio_console {
            layers.push(console_subscriber::spawn().boxed());
        }

        if let Some(registry) = config.prom_registry
            && !config.disable_span_latency
        {
            let span_lat_layer = PrometheusSpanLatencyLayer::try_new(&registry, 15)
                .expect("Could not initialize span latency layer");
            layers.push(span_lat_layer.with_filter(span_filter.clone()).boxed());
        }

        let mut trace_filter_handle = None;
        let mut file_output = CachedOpenFile::new::<&str>(None).unwrap();
        let mut provider = None;
        let sampler = SamplingFilter::new(config.sample_rate);
        let service_name = env::var("OTEL_SERVICE_NAME").unwrap_or("sui-node".to_owned());

        if config.enable_otlp_tracing {
            let trace_file = env::var("TRACE_FILE").ok();
            let mut otel_kv_vec = vec![opentelemetry::KeyValue::new(
                "service.name",
                service_name.clone(),
            )];
            if let Ok(namespace) = env::var("NAMESPACE") {
                otel_kv_vec.push(opentelemetry::KeyValue::new("service.namespace", namespace));
            }
            if let Ok(hostname) = env::var("HOSTNAME") {
                otel_kv_vec.push(opentelemetry::KeyValue::new("host", hostname));
            }
            if let Ok(network) = env::var("NETWORK") {
                otel_kv_vec.push(opentelemetry::KeyValue::new("network", network));
            }

            let resource = Resource::new(otel_kv_vec);
            let sampler = Sampler::ParentBased(Box::new(sampler.clone()));

            // We can either do file output or OTLP, but not both. tracing-opentelemetry
            // only supports a single tracer at a time.
            let telemetry = if let Some(trace_file) = trace_file {
                let exporter =
                    FileExporter::new(Some(trace_file.into())).expect("Failed to create exporter");
                file_output = exporter.cached_open_file.clone();
                let processor = BatchSpanProcessor::builder(exporter, runtime::Tokio).build();

                let p = TracerProvider::builder()
                    .with_resource(resource)
                    .with_sampler(sampler)
                    .with_span_processor(processor)
                    .build();

                let tracer = p.tracer(service_name);
                provider = Some(p);

                tracing_opentelemetry::layer().with_tracer(tracer)
            } else {
                let endpoint = env::var("OTLP_ENDPOINT")
                    .unwrap_or_else(|_| "http://localhost:4317".to_string());
                let otlp_exporter = opentelemetry_otlp::SpanExporter::builder()
                    .with_tonic()
                    .with_endpoint(endpoint)
                    .build()
                    .unwrap();
                let tracer_provider = opentelemetry_sdk::trace::TracerProvider::builder()
                    .with_resource(resource)
                    .with_sampler(sampler)
                    .with_batch_exporter(otlp_exporter, runtime::Tokio)
                    .build();
                let tracer = tracer_provider.tracer(service_name);
                tracing_opentelemetry::layer().with_tracer(tracer)
            };

            // Enable Trace Contexts for tying spans together
            opentelemetry::global::set_text_map_propagator(
                opentelemetry_sdk::propagation::TraceContextPropagator::new(),
            );

            let trace_env_filter = EnvFilter::try_from_env("TRACE_FILTER").unwrap();
            let (trace_env_filter, reload_handle) = reload::Layer::new(trace_env_filter);
            trace_filter_handle = Some(FilterHandle {
                reload: reload_handle,
                max_event_level: None,
            });

            layers.push(telemetry.with_filter(trace_env_filter).boxed());
        }

        let (nb_output, worker_guard) = get_output(config.log_file.clone());
        // Flush guards for any per-target files opened below; kept alive in TelemetryGuards.
        let mut file_guards: Vec<WorkerGuard> = Vec::new();
        if config.json_log_output {
            if !config.log_targets.is_empty() {
                eprintln!(
                    "telemetry: RUST_LOG_TARGETS is ignored because RUST_LOG_JSON (global JSON output) is set"
                );
            }
            // Output to file or to stderr in a newline-delimited JSON format
            let json_layer = fmt::layer()
                .with_file(true)
                .with_line_number(true)
                .json()
                .with_writer(nb_output)
                .with_filter(log_filter)
                .boxed();
            layers.push(json_layer);
        } else {
            let with_ansi = config.log_file.is_none() && stderr().is_tty();

            if config.log_targets.is_empty() {
                // Output to file or to stderr with ANSI colors
                let fmt_layer = fmt::layer()
                    .with_ansi(with_ansi)
                    .with_writer(nb_output.clone())
                    .with_filter(log_filter)
                    .boxed();

                layers.push(fmt_layer);
            } else {
                // RUST_LOG_TARGETS routes individual tracing targets to their own format
                // and/or file. Targets reformatted as JSON on the stream, or sent to a
                // file, are excluded from the human-readable layer so each event is
                // emitted exactly once. The env filter above still governs whether these
                // events fire at all (so a target must also be enabled in `RUST_LOG`,
                // since the global level filter gates callsites by the env filter's max
                // level); this only changes where/how matching events are written.
                //
                // Text-on-stream targets need no special layer — they already appear on
                // the human-readable layer — so they are not excluded and get no layer.
                let excluded: Vec<String> = config
                    .log_targets
                    .iter()
                    .filter(|t| t.file.is_some() || t.format == LogFormat::Json)
                    .map(|t| t.target.clone())
                    .collect();
                // TRACE is the identity for the env filter's hint under `And`'s `min`, so the
                // human-readable layer keeps its env-filter level hint rather than degrading
                // to a dynamic per-event check.
                let exclude =
                    filter::filter_fn(move |meta| !target_matches(&excluded, meta.target()))
                        .with_max_level_hint(LevelFilter::TRACE);
                let fmt_layer = fmt::layer()
                    .with_ansi(with_ansi)
                    .with_writer(nb_output.clone())
                    .with_filter(log_filter.and(exclude))
                    .boxed();
                layers.push(fmt_layer);

                // One non-blocking writer per unique file, shared by that file's layers.
                // `open_target_file` panics if a file's directory cannot be created.
                let mut file_writers: HashMap<String, NonBlocking> = HashMap::new();
                for path in config.log_targets.iter().filter_map(|t| t.file.as_ref()) {
                    if !file_writers.contains_key(path) {
                        let (writer, guard) = open_target_file(path);
                        file_writers.insert(path.clone(), writer);
                        file_guards.push(guard);
                    }
                }

                // One layer per routed target: its format, to its sink (file or stream).
                for log_target in &config.log_targets {
                    // Text on the normal stream is already produced by the main layer.
                    if log_target.file.is_none() && log_target.format == LogFormat::Text {
                        continue;
                    }
                    let writer = match &log_target.file {
                        // Every file path was opened (or panicked) in the loop above, so the
                        // writer is guaranteed present; the default is unreachable.
                        Some(path) => file_writers
                            .get(path)
                            .cloned()
                            .unwrap_or_else(|| nb_output.clone()),
                        None => nb_output.clone(),
                    };
                    let target_filter = filter::Targets::new()
                        .with_target(log_target.target.clone(), LevelFilter::TRACE);
                    let layer = match log_target.format {
                        LogFormat::Json => fmt::layer()
                            .with_file(true)
                            .with_line_number(true)
                            .json()
                            .with_writer(writer)
                            .with_filter(target_filter)
                            .boxed(),
                        LogFormat::Text => fmt::layer()
                            .with_ansi(false)
                            .with_writer(writer)
                            .with_filter(target_filter)
                            .boxed(),
                    };
                    layers.push(layer);
                }
            }

            if config.log_file.is_none() && stderr().is_tty() && !config.user_info_target.is_empty()
            {
                // Add another printer that prints unadorned info messages to stderr
                let mut directives = String::from("none");
                for target in config.user_info_target {
                    directives.push_str(&format!(",{target}=info"));
                }

                let fmt_layer = fmt::layer()
                    .with_ansi(config.log_file.is_none() && stderr().is_tty())
                    .event_format(
                        fmt::format()
                            .without_time()
                            .with_target(false)
                            .with_level(false),
                    )
                    .with_writer(nb_output)
                    .with_filter(EnvFilter::new(directives))
                    .boxed();

                layers.push(fmt_layer);
            }
        }

        if config.enable_error_layer {
            layers.push(ErrorLayer::new(Pretty::default()).boxed())
        }

        let test_layer = if config.enable_test_layer {
            let test_layer = TestLayer::new();
            layers.push(test_layer.clone().boxed());
            Some(test_layer)
        } else {
            None
        };

        // Global level filter: rejects span callsites above span_level and event
        // callsites above the env filter's max level at registration time, preventing
        // the Registry from dispatching callsites that every per-layer filter would
        // immediately discard.
        //
        // Must be stacked on top of `layers` via `.with()` rather than pushed into the
        // Vec. `Vec<Layer>::register_callsite` returns the most permissive Interest
        // across its layers, so a `never()` from this filter would be overridden by
        // any layer (e.g. fmt+EnvFilter) returning `sometimes()`. As an outer
        // `Layered`, `pick_interest` short-circuits to `never()` and the inner stack
        // is never consulted.
        let global_filter = GlobalLevelFilter {
            max_span_level: span_level,
            max_event_level,
        };
        let subscriber = tracing_subscriber::registry()
            .with(layers)
            .with(global_filter);
        let subscriber_guard = if config.set_global_default {
            tracing::subscriber::set_global_default(subscriber)
                .expect("unable to initialize tracing subscriber");
            None
        } else {
            Some(tracing::subscriber::set_default(subscriber))
        };

        if config.panic_hook {
            set_panic_hook(config.crash_on_panic);
        }

        // The guard must be returned and kept in the main fn of the app, as when it's dropped then the output
        // gets flushed and closed. If this is dropped too early then no output will appear!
        let guards = TelemetryGuards::new(
            config_clone,
            worker_guard,
            file_guards,
            provider,
            subscriber_guard,
        );

        (
            guards,
            TracingHandle {
                log: log_filter_handle,
                trace: trace_filter_handle,
                file_output,
                test_layer,
                sampler,
            },
        )
    }
}

// Like Sampler::TraceIdRatioBased, but can be updated at runtime
#[derive(Debug, Clone)]
struct SamplingFilter {
    // Sampling filter needs to be fast, so we avoid a mutex.
    sample_rate: Arc<AtomicF64>,
}

impl SamplingFilter {
    fn new(sample_rate: f64) -> Self {
        SamplingFilter {
            sample_rate: Arc::new(AtomicF64::new(Self::clamp(sample_rate))),
        }
    }

    fn clamp(sample_rate: f64) -> f64 {
        // clamp sample rate to between 0.0001 and 1.0
        sample_rate.clamp(0.0001, 1.0)
    }

    fn update_sampling_rate(&self, sample_rate: f64) {
        // clamp sample rate to between 0.0001 and 1.0
        let sample_rate = Self::clamp(sample_rate);
        self.sample_rate.store(sample_rate, Ordering::Relaxed);
    }
}

impl ShouldSample for SamplingFilter {
    fn should_sample(
        &self,
        parent_context: Option<&Context>,
        trace_id: TraceId,
        name: &str,
        span_kind: &SpanKind,
        attributes: &[KeyValue],
        links: &[Link],
    ) -> SamplingResult {
        let sample_rate = self.sample_rate.load(Ordering::Relaxed);
        let sampler = Sampler::TraceIdRatioBased(sample_rate);

        sampler.should_sample(parent_context, trace_id, name, span_kind, attributes, links)
    }
}

/// Globally set a tracing subscriber suitable for testing environments
pub fn init_for_testing() {
    static LOGGER: Lazy<()> = Lazy::new(|| {
        let subscriber = ::tracing_subscriber::FmtSubscriber::builder()
            .with_env_filter(
                EnvFilter::builder()
                    .with_default_directive(LevelFilter::INFO.into())
                    .from_env_lossy(),
            )
            .with_file(true)
            .with_line_number(true)
            .with_test_writer()
            .finish();
        ::tracing::subscriber::set_global_default(subscriber)
            .expect("unable to initialize logging for tests");
    });

    Lazy::force(&LOGGER);
}

#[cfg(test)]
mod tests {
    use super::*;
    use prometheus::proto::MetricType;
    use std::time::Duration;
    use tracing::{debug, debug_span, info, trace_span, warn};

    #[test]
    #[should_panic]
    fn test_telemetry_init() {
        let registry = prometheus::Registry::new();
        // Default logging level is INFO, but here we set the span level to DEBUG.  TRACE spans should be ignored.
        let config = TelemetryConfig::new()
            .with_span_level(Level::DEBUG)
            .with_prom_registry(&registry);
        let _guard = config.init();

        info!(a = 1, "This will be INFO.");
        // Spans are debug level or below, so they won't be printed out either.  However latencies
        // should be recorded for at least one span
        debug_span!("yo span yo").in_scope(|| {
            // This debug log will not print out, log level set to INFO by default
            debug!(a = 2, "This will be DEBUG.");
            std::thread::sleep(Duration::from_millis(100));
            warn!(a = 3, "This will be WARNING.");
        });

        // This span won't be enabled
        trace_span!("this span should not be created").in_scope(|| {
            info!("This log appears, but surrounding span is not created");
            std::thread::sleep(Duration::from_millis(100));
        });

        let metrics = registry.gather();
        // There should be 1 metricFamily and 1 metric
        assert_eq!(metrics.len(), 1);
        assert_eq!(metrics[0].name(), "tracing_span_latencies");
        assert_eq!(metrics[0].get_field_type(), MetricType::HISTOGRAM);
        let inner = metrics[0].get_metric();
        assert_eq!(inner.len(), 1);
        let labels = inner[0].get_label();
        assert_eq!(labels.len(), 1);
        assert_eq!(labels[0].name(), "span_name");
        assert_eq!(labels[0].value(), "yo span yo");

        panic!("This should cause error logs to be printed out!");
    }

    // Both the following tests should be able to "race" to initialize logging without causing a
    // panic
    #[test]
    fn testing_logger_1() {
        init_for_testing();
    }

    #[test]
    fn testing_logger_2() {
        init_for_testing();
    }

    #[test]
    fn json_log_target_matching() {
        let targets = vec!["graphql_request".to_string(), "my_crate::api".to_string()];

        // Exact match and `mod::path` children of a configured target match.
        assert!(target_matches(&targets, "graphql_request"));
        assert!(target_matches(&targets, "graphql_request::capture"));
        assert!(target_matches(&targets, "my_crate::api"));
        assert!(target_matches(&targets, "my_crate::api::handler"));

        // Raw-prefix semantics, matching `RUST_LOG`/`Targets`: a target that shares a string
        // prefix also matches, even when it is not a `::` path child. This must agree with the
        // JSON layer's `Targets` filter so opted-in events are never emitted twice.
        assert!(target_matches(&targets, "graphql_request_internal"));
        assert!(target_matches(&targets, "my_crate::apidocs"));

        // Targets that do not share a prefix do not match.
        assert!(!target_matches(&targets, "graphql"));
        assert!(!target_matches(&targets, "other"));

        // An empty target list matches nothing.
        assert!(!target_matches(&[], "graphql_request"));
    }

    #[test]
    fn with_log_target_appends() {
        let config = TelemetryConfig::new()
            .with_log_target(
                "graphql_request",
                LogFormat::Json,
                Some("/var/log/x.ndjson"),
            )
            .with_log_target("foo", LogFormat::Text, None);
        assert_eq!(config.log_targets.len(), 2);
        assert_eq!(config.log_targets[0].target, "graphql_request");
        assert_eq!(config.log_targets[0].format, LogFormat::Json);
        assert_eq!(
            config.log_targets[0].file.as_deref(),
            Some("/var/log/x.ndjson")
        );
        assert_eq!(config.log_targets[1].target, "foo");
        assert_eq!(config.log_targets[1].format, LogFormat::Text);
        assert_eq!(config.log_targets[1].file, None);
    }

    #[test]
    fn parse_log_targets_formats_and_files() {
        // Bare target → text on the stream (the default format).
        let t = parse_log_targets("graphql_request");
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].target, "graphql_request");
        assert_eq!(t[0].format, LogFormat::Text);
        assert_eq!(t[0].file, None);

        // Format and/or file, comma-separated, with surrounding whitespace.
        let t = parse_log_targets(
            "a=text, b=json@/var/log/b.ndjson , c@/var/log/c.log, d=text@/var/log/d.log",
        );
        assert_eq!(t.len(), 4);
        assert_eq!(
            (&*t[0].target, t[0].format, t[0].file.as_deref()),
            ("a", LogFormat::Text, None)
        );
        assert_eq!(
            (&*t[1].target, t[1].format, t[1].file.as_deref()),
            ("b", LogFormat::Json, Some("/var/log/b.ndjson"))
        );
        // `@file` with no format defaults to text.
        assert_eq!(
            (&*t[2].target, t[2].format, t[2].file.as_deref()),
            ("c", LogFormat::Text, Some("/var/log/c.log"))
        );
        assert_eq!(
            (&*t[3].target, t[3].format, t[3].file.as_deref()),
            ("d", LogFormat::Text, Some("/var/log/d.log"))
        );

        // Empty / whitespace-only entries are ignored.
        assert!(parse_log_targets("").is_empty());
        assert!(parse_log_targets("  ,  , ").is_empty());
    }

    #[test]
    #[should_panic(expected = "cannot create directory for RUST_LOG_TARGETS file")]
    fn open_target_file_panics_on_uncreatable_dir() {
        // `/dev/null` is not a directory, so create_dir_all under it fails deterministically —
        // a bad RUST_LOG_TARGETS file path must hard-fail init rather than silently degrade.
        let _ = open_target_file("/dev/null/x/test.log");
    }
}
