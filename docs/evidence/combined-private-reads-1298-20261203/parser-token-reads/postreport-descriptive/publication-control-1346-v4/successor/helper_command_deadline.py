"""I bound reported child and EOF completions, not total owner-finalization time."""
class CommandDeadlineRefusal(RuntimeError):pass

def verify(start_ns,spawn_returned_ns,terminal_ns,stdout_complete_ns,stderr_complete_ns,seconds):
    ok=False;result=None
    try:
        valid=type(seconds) is int and 0<seconds<=60
        times=(start_ns,spawn_returned_ns,terminal_ns,stdout_complete_ns,stderr_complete_ns)
        valid=valid and all(type(value) is int and 0<=value<(1<<127) for value in times)
        if valid:
            deadline=start_ns+seconds*1_000_000_000
            completion=max(terminal_ns,stdout_complete_ns,stderr_complete_ns)
            valid=(deadline<(1<<127) and start_ns<=spawn_returned_ns and
                   all(spawn_returned_ns<=value<=deadline for value in times[2:]))
            if valid:result=(deadline,completion);ok=True
    except Exception:pass
    if not ok:raise CommandDeadlineRefusal('I refuse my preparatory command completion deadline.')
    return result
