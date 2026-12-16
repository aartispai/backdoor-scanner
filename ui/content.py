"""Static page text. Display only."""

def header(num, crumb, title, lede=None, big=False):
    return (f'<div class="eyebrow"><span class="num">{num}</span>{crumb}</div><h1 class="{"h-xl" if big else "h-l"}">{title}</h1>'
            + (f'<p class="lede">{lede}</p>' if lede else ""))
