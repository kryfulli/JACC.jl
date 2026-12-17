# Stream events: device timestamps and device-side ordering between streams.
#
# A backend with native events (CUDA, AMDGPU) overloads the four
# `(backend, ...)` / event-typed methods below in its extension. Every other
# backend gets the host fallback, `HostEvent`, so code written against this
# API runs unchanged everywhere — only less precise, and with host-side
# ordering:
#
#   record_event       stamps the host clock (no device ordering — the work
#                      enqueued before it may still be running);
#   stream_wait_event  blocks the HOST until the recorded stream drains (the
#                      only ordering a backend without events can give);
#   event_synchronize  the same host block;
#   event_elapsed      the difference of the two host stamps.

"""
    HostEvent

Fallback event of a backend without native events: the stream it was last
recorded on and the host clock (`time_ns()`) at that call.
"""
mutable struct HostEvent
    stream::Any
    t_ns::UInt64
end

"""
    create_event([backend]; timing=true)

Create a reusable stream event. `timing=false` asks for a cheaper event that can
only order streams (`stream_wait_event`), not be timed (`event_elapsed`); the
host fallback ignores it.
"""
create_event(; kw...) = create_event(default_backend(); kw...)
create_event(::Any; timing::Bool = true) = HostEvent(nothing, UInt64(0))

"""
    record_event(ev, stream=default_stream())

Record `ev` on `stream`: it completes once all the work enqueued on `stream`
before this call has completed. Returns `ev`. Recording an event again moves
it to the new point.
"""
record_event(ev) = record_event(ev, default_stream())
function record_event(ev::HostEvent, stream)
    ev.stream = stream
    ev.t_ns = time_ns()
    return ev
end

"""
    stream_wait_event(stream, ev)

Make the work enqueued on `stream` after this call wait until `ev` completes.
On a backend with native events this does not block the host. The host
fallback blocks the host until `ev`'s stream has drained.
"""
function stream_wait_event(stream, ev::HostEvent)
    event_synchronize(ev)
    return nothing
end

"""
    event_synchronize(ev)

Block the host until `ev` has completed.
"""
function event_synchronize(ev::HostEvent)
    b = default_backend()
    ev.stream === nothing ? synchronize(b) : synchronize(b; stream = ev.stream)
    return nothing
end

"""
    event_elapsed(start, stop) -> Float64

Seconds elapsed between two completed events (`stop` recorded after `start`).
On CUDA the resolution is about half a microsecond and both events must have
been created with `timing=true`.
"""
event_elapsed(a::HostEvent, b::HostEvent) =
    (Int64(b.t_ns) - Int64(a.t_ns)) * 1e-9
