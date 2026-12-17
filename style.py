import plotly.graph_objects as go
import plotly.io as pio

def make_template(
    *, background, foreground, grid, colors,
    font="Arial, sans-serif", axis_lines=False,
):
    template = go.layout.Template(pio.templates["plotly_white"])
    template.layout.update(
        paper_bgcolor=background,
        plot_bgcolor=background,
        font=dict(family=font, size=14, color=foreground),
        title=dict(x=0.04, xanchor="left", font=dict(size=22)),
        colorway=colors,
        margin=dict(l=65, r=30, t=75, b=60),
        xaxis=dict(                  
            showgrid=False,          # Blendet die Gitternetzlinien der X-Achse aus.
            zeroline=False,          # Blendet die Linie bei x = 0 aus.
            showline=axis_lines,     # Zeigt die Achsenlinie an, wenn axis_lines True ist.
            linecolor=foreground,    # Verwendet foreground als Farbe der Achsenlinie.
            automargin=True,         # Vergrößert bei Bedarf den Rand für Achsenbeschriftungen.
        ),                           
        yaxis=dict(                
            showgrid=True,           # Zeigt horizontale Gitternetzlinien an.
            gridcolor=grid,          # Verwendet grid als Farbe der Gitternetzlinien.
            zeroline=False,          # Blendet die gesonderte Nulllinie bei y = 0 aus.
            showline=axis_lines,     # Zeigt die Achsenlinie an, wenn axis_lines True ist.
            linecolor=foreground,    # Verwendet foreground als Farbe der Achsenlinie.
            automargin=True,         # Vergrößert bei Bedarf den Rand für Achsenbeschriftungen.
        ),                           
        hoverlabel=dict(bgcolor=background, font=dict(color=foreground)),
    )
    return template

PASTELL = make_template(
    background="#FFF9F3",
    foreground="#332C38",
    grid="#EADFD9",
    colors=["#547CB5", "#B65C78", "#468579", "#8A6AAE"],
)