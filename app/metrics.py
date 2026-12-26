from prometheus_client import Counter, Summary, start_http_server

requests_counter = Counter("total_requests", "Total requests")
errors_counter = Counter("total_errors", "Total errors")
processing_time_s = Summary("processing_time_s", "Processing time (s)")
def inc_requests() -> None:
    requests_counter.inc()

def inc_errors() -> None:
    errors_counter.inc()

def log_processing_time(seconds : float) -> None:
    processing_time_s.observe(seconds)

start_http_server(5544)