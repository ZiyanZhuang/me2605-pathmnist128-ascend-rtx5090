"""Exact E2 canvas schedules with matched count or input-area controls."""
SHAPES = {
    "ramp": ((52,160),(96,192),(108,224)),
    "reverse": ((96,192),(52,160),(108,224)),
    "jump": ((104,160),(152,224)),
}
WIDTHS = (256,768,1280)
POLICIES = ("none",)+tuple(f"{key}-{w}" for w in WIDTHS for key in SHAPES)


def schedule(policy, updates):
    if policy == "none":
        return ()
    rule, window = policy.rsplit("-",1)
    factor = int(window)//256
    if int(window) not in WIDTHS or updates < int(window):
        raise ValueError("E2 schedule does not fit its full batches")
    segments = []
    first = 1
    for count,edge in SHAPES[rule]+((0,224),):
        if count:
            last = first+count*factor-1
        elif first <= updates:
            last = updates
        else:
            continue
        segments.append((first,last,edge))
        first=last+1
    return tuple(segments)


def edges(segments):
    return tuple(edge for first,last,edge in segments for _ in range(last-first+1))


def area(segments):
    return sum((last-first+1)*edge*edge for first,last,edge in segments)

