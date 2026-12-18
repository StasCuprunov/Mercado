import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from scipy import stats                  # statistische Verteilungen und Tests
from style import PASTELL

# display() zeigt Tabellen im Notebook an. Außerhalb von Jupyter wird einfach print() benutzt.
try:
    from IPython.display import display
except ImportError:
    display = print

# Zahlen in Tabellen mit Tausendertrennzeichen und 3 Nachkommastellen anzeigen
pd.options.display.float_format = "{:,.3f}".format


GROUPS = ["≤ 7", "> 7 bis 14", "> 14 bis 21", "> 21"]            # die vier Lieferdauergruppen (in Tagen)
LABEL_IN, LABEL_BETWEEN = "innerhalb Bundesstaat", "zwischen Bundesstaaten"
FARBEN = PASTELL.layout.colorway   
COLORS = {LABEL_IN: FARBEN[0], LABEL_BETWEEN: FARBEN[1]}
GROUP_COLORS = ["#440154", "#31688e", "#35b779", "#fde725"]       # eine Farbe je Lieferdauergruppe
TEMPLATE = PASTELL                                          
YEAR_COLORS = {2017: FARBEN[2], 2018: FARBEN[3]}                  # Farbe je Kaufjahr (Grün / Violett) in Grafik d)
MIN_N = 30                                                         # Mindestzahl Bestellungen je Versandart und Gruppe (c, d)



def reviews_table():
    # Lädt die benötigten Daten aus der merged Bestelltabelle. Danach Filterung nach gültige schlechte Bewertungen.
    
    cols = ["order_id", "customer_unique_id", "order_purchase_timestamp",
            "order_delivered_customer_date", "order_estimated_delivery_date",
            "interstate_shipping", "position_number", "last_review_score"]
    raw = pd.read_parquet(Path.cwd() / "merged_data" / "merged_orders_table.parquet", columns=cols)

    # Sicherheitsprüfung: Jede Bestellung darf nur einmal vorkommen. Sonst hätte ein Join Zeilen verdoppelt.
    assert raw["order_id"].is_unique, "order_id nicht eindeutig -> Join hat Zeilen vervielfacht"

    steps = [("gelieferte Bestellungen (merged_orders_table)", raw)]
    d = raw[raw["order_delivered_customer_date"].notna() & raw["order_estimated_delivery_date"].notna()]
    steps.append(("... mit tatsächlichem und zugesagtem Liefertermin", d))
    d = d[d["last_review_score"].between(1, 5)]
    steps.append(("... mit gültiger letzter Bewertung (1-5)", d))
    d = d[d["position_number"].notna()].copy()
    steps.append(("... mit mindestens einer Position (Versandart bestimmbar)", d))

    # Zeitangaben in echte Datumswerte umwandeln, damit man damit rechnen kann
    d["order_purchase_timestamp"] = pd.to_datetime(d["order_purchase_timestamp"])
    d["order_delivered_customer_date"] = pd.to_datetime(d["order_delivered_customer_date"])

    # Lieferdauer in Tagen (mit Nachkommastellen: 7,5 Tage bleiben 7,5 und werden nicht auf 7 abgeschnitten)
    d["delivery_days"] = (d["order_delivered_customer_date"] - d["order_purchase_timestamp"]) / pd.Timedelta(days=1)

    # Lieferdauer in vier Gruppen einteilen: bis 7 Tage, über 7 bis 14, über 14 bis 21, über 21
    d["dur_group"] = pd.cut(d["delivery_days"], bins=[-np.inf, 7, 14, 21, np.inf], labels=GROUPS)

    # Schlechte Bewertung: 1 = ja (Note 1 oder 2), 0 = nein
    d["bad_review"] = (d["last_review_score"] <= 2).astype(int)

    # Versandart: 1 = zwischen Bundesstaaten, 0 = innerhalb
    d["interstate"] = d["interstate_shipping"].astype(int)
    d["shipping"] = np.where(d["interstate"] == 1, LABEL_BETWEEN, LABEL_IN)

    d["year"] = d["order_purchase_timestamp"].dt.year

    # Übersichtstabelle der Filterschritte
    steps_table = pd.DataFrame({"Schritt": [s for s, _ in steps],
                                "Bestellungen": [len(x) for _, x in steps],
                                "Kunden": [x["customer_unique_id"].nunique() for _, x in steps]})
    return d, steps_table


def cluster_ols(y, X, groups):# mittels KI generiert
    # Lineare Regression mit clusterrobusten Standardfehlern.
    #
    # Vereinfacht: Wir legen eine Gerade durch die Daten und bestimmen, wie genau ihre Werte geschätzt sind.
    # Der Standardfehler (SE) misst diese Ungenauigkeit. "Clusterrobust" heißt: Bestellungen desselben Kunden
    # (`groups`) werden als zusammengehörig behandelt, weil sie sich ähneln können.
    #
    # Rückgabe: Koeffizienten, deren Standardfehler und die Anzahl der Cluster (= Kunden).
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape                                   # n = Anzahl Beobachtungen, k = Anzahl Koeffizienten
    xtx_inv = np.linalg.pinv(X.T @ X)   #pseudoinverse der Matrix wird berechnet, wird gebraucht für Berechnung der Regressionskoeffizienten und clusterrobusten Varianz
    beta = xtx_inv @ X.T @ y                         # geschätzte Koeffizienten (bei einer 0/1-Variablen: Mittelwerte)
    resid = y - X @ beta                             # Abweichung jedes Falls vom Schätzwert

    codes, _ = pd.factorize(np.asarray(groups))      # jedem Kunden eine Nummer geben
    g = codes.max() + 1                              # Anzahl der Kunden (Cluster)
    s = np.zeros((g, k))
    np.add.at(s, codes, X * resid[:, None])          # Abweichungen je Kunde aufsummieren
    # Varianz mit Korrekturfaktor für die Anzahl Cluster und Beobachtungen (sog. "CR1")
    v = (g / (g - 1)) * ((n - 1) / (n - k)) * xtx_inv @ (s.T @ s) @ xtx_inv
    return beta, np.sqrt(np.diag(v)), g


def _ci(b, se, g, level=0.95):# mittels KI generiert
    #b: geschätzter Regressionskoeffizient, se: standard error, g: kundencluster
    # Aus einem Schätzwert `b` und seinem Standardfehler `se` das 95-%-Konfidenzintervall und den p-Wert berechnen.
    #
    # Der p-Wert sagt: Wie wahrscheinlich wäre ein so großer Unterschied, wenn es in Wirklichkeit keinen gäbe?
    # Ein sehr kleiner p-Wert spricht gegen "nur Zufall". Er sagt aber nichts über die Größe oder die Ursache.
    t = stats.t.ppf(1 - (1 - level) / 2, g - 1)                       # Faktor für das KI (ca. 1,96)
    p = 2 * stats.t.sf(abs(b / se), g - 1) if se > 0 else np.nan      # p-Wert (zweiseitig)
    return b - t * se, b + t * se, p    #Tupel mit untere Grenze KI, obere Grenze KI, p-Wert


def shares_table(data, by="dur_group", outcome="bad_review"):
    # Tabelle: Für jede Gruppe (Spalte `by`) die Anzahl, die Zahl der schlechten Bewertungen, deren Anteil und das KI.
    rows = []
    for key, grp in data.groupby(by, observed=True):
        # Der Mittelwert einer 0/1-Spalte ist genau der Anteil der Einsen -> Anteil + Standardfehler
        b, se, g = cluster_ols(grp[outcome], np.ones((len(grp), 1)), grp["customer_unique_id"])
        lo, hi, _ = _ci(b[0], se[0], g)
        rows.append({by: key, "n": len(grp), "n_schlecht": int(grp[outcome].sum()),
                     "Anteil": b[0], "KI_unten": max(lo, 0), "KI_oben": min(hi, 1)})   # Anteil bleibt zwischen 0 und 1
    return pd.DataFrame(rows)


def diff_states(data, outcome="bad_review", adjust=None):
    # berechnet Anteilsdifferenz von (zwischen - innerhalb) Bewertungen

    X = [np.ones(len(data)), data["interstate"].values]
    if adjust is not None:
        # Je Lieferdauergruppe eine 0/1-Spalte (die erste Gruppe dient als Vergleichsbasis und fällt weg)
        X += list(pd.get_dummies(data[adjust], drop_first=True).astype(float).values.T)
    b, se, g = cluster_ols(data[outcome], np.column_stack(X), data["customer_unique_id"])
    lo, hi, p = _ci(b[1], se[1], g)
    return {"diff": b[1], "KI_unten": lo, "KI_oben": hi, "p": p}


def _format_ci(res):
    # Konfidenzintervall als Text in Prozentpunkten formatieren
    return f"[{res['KI_unten'] * 100:+.2f}; {res['KI_oben'] * 100:+.2f}]"


def review_overview(d):
    # Kreuztabelle: Zeilen = Note, Spalten = Versandart, dazu eine Summenzeile/-spalte "Gesamt"
    counts = pd.crosstab(d["last_review_score"].astype(int), d["shipping"], margins=True, margins_name="Gesamt")
    counts = counts[[LABEL_IN, LABEL_BETWEEN, "Gesamt"]]
    counts["Anteil_gesamt"] = counts["Gesamt"] / counts.loc["Gesamt", "Gesamt"]    # Anteil jeder Note an allen
    counts["Kategorie"] = ["schlecht" if i in (1, 2) else "nicht schlecht" if i != "Gesamt" else "" for i in counts.index]
    display(counts)

    n_bad = int(d["bad_review"].sum())
    print(f"Alle Bewertungen: {len(d):,} (je Bestellung die letzte Bewertung); davon schlecht (Note 1-2): {n_bad:,} "
          f"({n_bad / len(d):.1%}), nicht schlecht (Note 3-5): {len(d) - n_bad:,}")
    return counts


def plot_total_and_bad(tab, x, title, xlabel=None, width=650):
    # Erstellt Säulendiagramm für Gesamtzahl und Anzahl/Anteil schlechter Bewertungen

    labels = tab[x].astype(str)   # Gruppennamen als Text (auch bei Kategorien wie den Lieferdauergruppen)
    # Sehr kleine Säulen (unter 15 % der größten): beide Zahlen in EINE Beschriftung, sonst überlagern sie sich
    small = (tab["n"] < 0.15 * tab["n"].max()).tolist() # Prüft, ob eine Gruppe weniger als 15 % der Bestellungen der größten Gruppe hat. Kleine Gruppen erhalten True, damit ihre Beschriftungen im Diagramm angepasst werden können. (hellgraue Beschrifftung bei Lieferdauer >21 enthält "davon schlechte")
    fig = go.Figure()
    # Äußere Säule
    fig.add_bar(x=labels,
                y=tab["n"],
                width=0.6,
                name="alle Bewertungen",
                marker_color= FARBEN[0],
                opacity=0.35,
                text=[f"{n:,}<br>davon schlecht: {nb:,} ({a:.1%})" if sm else f"{n:,}"
                      for n, nb, a, sm in zip(tab["n"], tab["n_schlecht"], tab["Anteil"], small)],
                textposition="outside",
                hovertemplate="%{x}<br>alle Bewertungen: %{y:,}<extra></extra>")
    # Innere Säule
    fig.add_bar(x=labels,
                y=tab["n_schlecht"],
                width=0.6, name="davon schlecht (Note 1-2)",
                marker_color= FARBEN[1],
                text=["" if sm else f"{int(n):,}<br>({a:.1%})"
                      for n, a, sm in zip(tab["n_schlecht"], tab["Anteil"], small)],
                textposition="outside",
                customdata=tab["Anteil"] * 100,
                hovertemplate="%{x}<br>schlechte Bewertungen: %{y:,} (%{customdata:.1f} %)<extra></extra>")
    # barmode="overlay": die Säulen werden übereinandergelegt statt nebeneinander
    fig.update_layout(barmode="overlay",
                      title=title,
                      template=TEMPLATE,
                      xaxis_title=xlabel, yaxis_title="Anzahl Bestellungen",
                      yaxis_range=[0, tab["n"].max() * 1.15],
                      legend=dict(orientation="h", y=-0.15),
                      width=width,
                      height=480)
    fig.show()


def plot_bad_shares(tab, x, title, xlabel=None, width=650):# mittels KI
    # Säulendiagramm mit prozentualen Anteilen schlechter Bewertungen.
    # Eine Säule je Gruppe: Anteil schlechter Bewertungen.
    # Zusätzlich werden 95-%-Konfidenzintervalle angezeigt.

    labels = tab[x].astype(str)

    fig = go.Figure()

    fig.add_bar(
        x=labels,
        y=tab["Anteil"],
        name="Anteil schlechter Bewertungen",
        marker_color=FARBEN[1],
        text=[f"{a:.1%}" for a in tab["Anteil"]],
        textposition="outside",

        # 95-%-Konfidenzintervall als Fehlerbalken
        error_y=dict(
            type="data",
            symmetric=False,
            array=tab["KI_oben"] - tab["Anteil"],
            arrayminus=tab["Anteil"] - tab["KI_unten"]
        ),

        customdata=tab[["n", "n_schlecht"]].to_numpy(),

        hovertemplate=(
            "%{x}<br>"
            "Anteil schlechter Bewertungen: %{y:.1%}<br>"
            "Alle Bestellungen: %{customdata[0]:,}<br>"
            "Schlechte Bewertungen: %{customdata[1]:,}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        title=title,
        template=TEMPLATE,
        xaxis_title=xlabel,
        yaxis_title="Anteil schlechter Bewertungen",
        yaxis_tickformat=".0%",
        yaxis_range=[
            0,
            min(1.0, max(tab["KI_oben"].max() * 1.2, 0.1))
        ],
        width=width,
        height=480
    )

    fig.show()


def question_3_point_1a(d):
    # a) Unterscheidet sich der Anteil schlechter Bewertungen zwischen "innerhalb" und "zwischen" Bundesstaaten?

    review_overview(d)

    # Anteil schlechter Bewertungen je Versandart (mit KI) und die Differenz zwischen beiden
    tab = shares_table(d, "shipping").set_index("shipping").loc[[LABEL_IN, LABEL_BETWEEN]].reset_index()
    res = diff_states(d)

    # Vergleichsrechnung: normaler Chi-Quadrat-Test. Er geht von unabhängigen Bestellungen aus und ignoriert,
    # dass manche Kunden mehrfach bestellen. Deshalb dient er hier nur zum Vergleich mit dem clusterrobusten Ergebnis.
    _, p_naive, _, _ = stats.chi2_contingency(pd.crosstab(d["shipping"], d["bad_review"]))

    # Kontrollrechnung: Nur die ERSTE Bestellung jedes Kunden verwenden. So kommt jeder Kunde nur einmal vor,
    first = d.sort_values(["order_purchase_timestamp", "order_id"]).drop_duplicates("customer_unique_id")
    res_first = diff_states(first)

    display(tab)
    print(f"Differenz (zwischen − innerhalb): {res['diff'] * 100:+.2f} pp, 95-%-KI {_format_ci(res)}, "
          f"p = {res['p']:.2g} (clusterrobust); naiver Chi²-Test: p = {p_naive:.2g}")
    print(f"Sensitivität (nur 1. Bestellung je Kunde, n={len(first):,}): {res_first['diff'] * 100:+.2f} pp, "
          f"KI {_format_ci(res_first)}")

    plot_total_and_bad(tab, "shipping", "Bewertungen nach Versandart: alle und davon schlechte")
    plot_bad_shares(tab, "shipping", "Anteil schlechter Bewertungen nach Versandart")
    return {"table": tab, "diff": res, "diff_first_order_only": res_first}


def delivery_vs_shipping(d):
    # b Wie hängt die Lieferdauer mit der Versandart zusammen (innerhalb vs. zwischen Bundesstaaten)?

    # Kennzahlen der Lieferdauer je Versandart: Mittelwert, Median (50 %), Quartile (25 %/75 %), 90 %-Wert
    desc = d.groupby("shipping")["delivery_days"].describe(percentiles=[.25, .5, .75, .9]).loc[[LABEL_IN, LABEL_BETWEEN]]
    display(desc)

    # Um wie viele Tage dauert der Versand zwischen Bundesstaaten im Mittel länger? (mit 95-%-KI)
    X = np.column_stack([np.ones(len(d)), d["interstate"]])
    b, se, g = cluster_ols(d["delivery_days"], X, d["customer_unique_id"])
    lo, hi, _ = _ci(b[1], se[1], g)
    print(f"Mittelwertdifferenz (zwischen − innerhalb): {b[1]:+.1f} Tage, 95-%-KI [{lo:+.1f}; {hi:+.1f}] (clusterrobust)")
    print(f"Median innerhalb/zwischen: {d.loc[d.interstate == 0, 'delivery_days'].median():.1f} / "
          f"{d.loc[d.interstate == 1, 'delivery_days'].median():.1f} Tage")

    fig = go.Figure()
    for lab in [LABEL_IN, LABEL_BETWEEN]:
        days = d.loc[d.shipping == lab, "delivery_days"].clip(upper=60)
        counts, edges = np.histogram(days, bins=61, range=(0, 61))      # 61 Säulen: 0-1, 1-2, ..., 59-60, ab 60
        density = counts / counts.sum()
        names = [f"{int(e)} bis unter {int(e) + 1} Tage" for e in edges[:-1]]
        names[-1] = "ab 60 Tage"
        fig.add_bar(x=edges[:-1] + 0.5,
                    y=density,
                    name=lab,
                    marker_color=COLORS[lab],
                    opacity=0.6,
                    text=names,
                    textposition="none",
                    customdata=counts,       # text/customdata nur für den Hover
                    hovertemplate="%{text}<br>Dichte: %{y:.3f}<br>Bestellungen: %{customdata:,}<extra>" + lab + "</extra>")
    fig.update_layout(barmode="overlay",
                      template=TEMPLATE,
                      title="Verteilung der Lieferdauer",
                      xaxis_title="Lieferdauer (Tage, ab 60 zusammengefasst)",
                      yaxis_title="Anteil der Bestellungen",
                      bargap=0.05,
                      legend=dict(orientation="h", y=-0.25), width=650, height=420)
    fig.show()

    return {"delivery_by_shipping": desc, "mean_diff_days": b[1], "mean_diff_ci": (lo, hi)}


def plot_bad_by_days(d, max_days=40, mode="share"):
    # Berechnet Anteil schlechter Bewertungen für jede Lieferdauer in Tagen

    # mode="share": y = Anteil schlechter Bewertungen von allen Bestellungen vom Tag

    # Lieferdauer in ganze Tage umrechnen (abrunden) und ab max_days zusammenfassen
    day = np.floor(d["delivery_days"]).clip(lower=0, upper=max_days).astype(int)

    tab = d.assign(day=day).groupby("day")["bad_review"].agg(n="size", n_schlecht="sum").reset_index()
    tab["Anteil"] = tab["n_schlecht"] / tab["n"]

    names = [f"{t} bis unter {t + 1} Tage" for t in tab["day"]]
    names = [f"ab {max_days} Tage" if t == max_days else n for t, n in zip(tab["day"], names)]

    fig = go.Figure()
    if mode == "share":
        hover = ("%{text}<br>Anteil schlecht: %{y:.1f} %"
                 "<br>Bestellungen: %{customdata[0]:,}<br>davon schlecht: %{customdata[1]:,}<extra></extra>")
        # x + 0.5: Die Säule steht mittig über ihrem Tag
        fig.add_bar(x=tab["day"] + 0.5, y=tab["Anteil"] * 100,
                    marker_color=FARBEN[1],
                    name="Anteil schlecht",
                    text=names, textposition="none",                                 # text nur für den Hover
                    customdata=np.column_stack([tab["n"], tab["n_schlecht"]]),
                    hovertemplate=hover)

        fig.update_layout(yaxis_title="Anteil schlechter Bewertungen (%)", showlegend=False)
    else:   # Darstellung in absoluten Zahlen wird nicht genutzt
        fig.add_bar(x=tab["day"] + 0.5, y=tab["n"],
                    marker_color=FARBEN[0],
                    opacity=0.35,
                    name="alle Bewertungen",
                    text=names,
                    textposition="none",
                    hovertemplate="%{text}<br>alle Bewertungen: %{y:,}<extra></extra>")
        fig.add_bar(x=tab["day"] + 0.5, y=tab["n_schlecht"],
                    marker_color=FARBEN[1],
                    name="davon schlecht (Note 1-2)",
                    text=names, textposition="none",
                    hovertemplate="%{text}<br>schlechte Bewertungen: %{y:,}<extra></extra>")
        fig.update_layout(barmode="overlay",
                          yaxis_title="Anzahl Bestellungen",
                          legend=dict(orientation="h", y=-0.2))
    fig.update_layout(template=TEMPLATE,
                      title="Schlechte Bewertungen nach Lieferdauer",
                      xaxis_title=f"Lieferdauer in Tagen (ab {max_days} Tagen zusammengefasst)",
                      xaxis=dict(dtick=5), bargap=0.1, width=800, height=450)
    fig.show()
    return tab


def delivery_vs_bad_reviews(d):
    # untersucht Zusammenhang zwischen Lieferdauer & schlechten Bewertungen (zuerst Spearman-Rangkorrelation und danach Darstellung)
    
    # Spearman-Korrelation: Maß dafür, ob längere Lieferdauer tendenziell mit schlechteren Bewertungen einhergeht.
    # Werte nahe 0 = kaum Zusammenhang, Werte nahe 1 = starker gleichgerichteter Zusammenhang.
    rho, _ = stats.spearmanr(d["delivery_days"], d["bad_review"])
    print(f"Spearman-Korrelation Lieferdauer ↔ schlechte Bewertung: ρ = {rho:.3f}; "
          f"Anteil schlechter Bewertungen insgesamt: {d['bad_review'].mean():.1%}")

    # Grafik: Anteil schlechter Bewertungen je Lieferdauer-Tag
    tab = plot_bad_by_days(d)
    return {"bad_by_day": tab, "spearman": rho}


def question_3_point_1b(d):
    res_shipping = delivery_vs_shipping(d)
    res_reviews = delivery_vs_bad_reviews(d)
    return {**res_shipping, **res_reviews}


def stratified_table(data, by="dur_group"):
    # Vergleicht den Anteil schlechter Bewertungen zwischen Bestellungen innerhalb und zwischen Bundesstaaten getrennt für jede Lieferdauergruppe.
    # Wenn beide Versandarten mindestens MIN_N Bestellungen enthalten, werden zusätzlich die Differenz, das 95-%-Konfidenzintervall und der p-Wert berechnet

    rows = []
    for key, grp in data.groupby(by, observed=True):# für jede Gruppe: Name (key) und Teiltabelle (grp)
        n_in, n_btw = (grp["interstate"] == 0).sum(), (grp["interstate"] == 1).sum()
        row = {by: key, "n_innerhalb": n_in, "n_zwischen": n_btw,
               "Anteil_innerhalb": grp.loc[grp["interstate"] == 0, "bad_review"].mean(),
               "Anteil_zwischen": grp.loc[grp["interstate"] == 1, "bad_review"].mean()}
        if min(n_in, n_btw) >= MIN_N:# nur auswerten, wenn beide Versandarten genug Fälle haben
            r = diff_states(grp)
            row.update({"Diff_pp": r["diff"] * 100, "KI_unten_pp": r["KI_unten"] * 100,
                        "KI_oben_pp": r["KI_oben"] * 100, "p": r["p"]})
        rows.append(row)
    return pd.DataFrame(rows)


def difference_table(strat, crude):
    # Erstellt eine gemeinsame Tabelle mit der Rohdifferenz aus der Gesamtanalyse und den Differenzen der einzelnen Lieferdauergruppen.

    rows = [{"label": "gesamt<br>roh (wie a)", "diff": crude["diff"] * 100,
             "lo": crude["KI_unten"] * 100, "hi": crude["KI_oben"] * 100}]
    for _, r in strat.dropna(subset=["Diff_pp"]).iterrows():               # Gruppen mit zu wenig Fällen entfallen (kein Diff_pp)
        rows.append({"label": f"{r['dur_group']} Tage", "diff": r["Diff_pp"],
                     "lo": r["KI_unten_pp"], "hi": r["KI_oben_pp"]})
    return pd.DataFrame(rows)


def plot_differences(dts, title):   # dts: Dictionary von Differenztabellen
    # Visualisierung der Differenzen in den Jahren 2017 & 2018

    fig = go.Figure()
    for name, dt in dts.items():
        fig.add_bar(x=dt["label"],
                    y=dt["diff"],
                    name=str(name),
                    marker_color=YEAR_COLORS.get(name, FARBEN[1]),               
                    error_y=dict(type="data", symmetric=False,                     # KI als Fehlerbalken (nach oben/unten verschieden lang)
                                 array=dt["hi"] - dt["diff"], arrayminus=dt["diff"] - dt["lo"]),
                    text=[f"{v:+.1f} pp" for v in dt["diff"]], textposition="outside",
                    hovertemplate="%{x}<br>Differenz: %{y:+.2f} pp<extra>" + str(name) + "</extra>")
    fig.add_hline(y=0, line_color="black", line_width=1)                           # Nulllinie = kein Unterschied

    fig.update_layout(barmode="group",
                      template=TEMPLATE,
                      title=title,
                      yaxis_title="Differenz in Prozentpunkten",
                      showlegend=len(dts) > 1,
                      legend=dict(orientation="h", y=-0.2),
                      width=900,
                      height=460)
    fig.show()


def question_3_point_1c(d):

    strat = stratified_table(d)
    display(strat)

    crude = diff_states(d)
    print(f"Rohdifferenz (aus a, ohne Berücksichtigung der Lieferdauer): "
          f"{crude['diff'] * 100:+.2f} pp  KI {_format_ci(crude)}")

    order = {LABEL_IN: 0, LABEL_BETWEEN: 1}                                # feste Reihenfolge: erst innerhalb, dann zwischen
    for group in GROUPS:
        grp = d[d["dur_group"] == group]                                   # nur Bestellungen dieser Lieferdauergruppe
        tab = shares_table(grp, "shipping")                                 # n, schlechte, Anteil und KI je Versandart
        tab = tab.sort_values("shipping", key=lambda col: col.map(order)).reset_index(drop=True)
        plot_total_and_bad(tab, "shipping", f"Lieferdauer {group} Tage<br>alle Bewertungen und davon schlechte")
        plot_bad_shares(tab, "shipping", f"Anteil schlechter Bewertungen bei Lieferdauer {group} Tage")



def year_overview(d, years):
    # Übersicht der Kaufjahre und Versandarten mit durchschnittlicher Lieferdauer, Bestellungen & Anteil schlechter Reviews

    t = (d[d["year"].isin(years)].groupby(["year", "shipping"])
          .agg(n=("order_id", "size"), mittlere_Lieferdauer=("delivery_days", "mean"), Anteil_schlecht=("bad_review", "mean")))
    return t

def plot_duration_by_year(d, years):
    # Darstellung des Vergleichs der Bestellungen pro Lieferdauer der Jahre

    fig = go.Figure()
    for yr in years:
        days = d.loc[d["year"] == yr, "delivery_days"].clip(upper=60)
        counts, edges = np.histogram(days, bins=61, range=(0, 61))
        share = counts / counts.sum()
        names = [f"{int(e)} bis unter {int(e) + 1} Tage" for e in edges[:-1]]
        names[-1] = "ab 60 Tage"
        fig.add_bar(x=edges[:-1] + 0.5, y=share, name=str(yr), marker_color=YEAR_COLORS.get(yr, "#999999"), opacity=0.6,
                    text=names, textposition="none", customdata=counts,
                    hovertemplate="%{text}<br>Anteil: %{y:.3f}<br>Bestellungen: %{customdata:,}<extra>" + str(yr) + "</extra>")
    fig.update_layout(barmode="overlay", template=TEMPLATE, title="Verteilung der Lieferdauer nach Kaufjahr",
                      xaxis_title="Lieferdauer (Tage, ab 60 zusammengefasst)", yaxis_title="Anteil der Bestellungen",
                      bargap=0.05, legend=dict(orientation="h", y=-0.25), width=650, height=420)
    fig.show()

def plot_bad_by_days_and_by_year(d, years, max_days=40):
    # Histogramm für Verteilung der schlechten Reviews in Abhängigkeit der Lieferdauer pro Jahr

    fig = go.Figure()
    tabs = {}
    for yr in years:
        dy = d[d["year"] == yr]
        day = np.floor(dy["delivery_days"]).clip(lower=0, upper=max_days).astype(int)
        tab = dy.assign(day=day).groupby("day")["bad_review"].agg(n="size", n_schlecht="sum").reset_index()
        tab["Anteil"] = tab["n_schlecht"] / tab["n"]
        tabs[yr] = tab
        names = [f"{t} bis unter {t + 1} Tage" for t in tab["day"]]
        names = [f"ab {max_days} Tage" if t == max_days else n for t, n in zip(tab["day"], names)]
        fig.add_bar(x=tab["day"] + 0.5,
                    y=tab["Anteil"] * 100,
                    name=str(yr),
                    marker_color=YEAR_COLORS.get(yr, "#999999"),
                    opacity=0.6,
                    text=names,
                    textposition="none",
                    customdata=np.column_stack([tab["n"], tab["n_schlecht"]]),
                    hovertemplate="%{text}<br>Anteil schlecht: %{y:.1f} %" "<br>Bestellungen: %{customdata[0]:,}<br>davon schlecht: %{customdata[1]:,}<extra>" + str(yr) + "</extra>")
    fig.update_layout(barmode="overlay",
                      template=TEMPLATE,
                      title="Schlechte Bewertungen nach Lieferdauer und Kaufjahr",
                      xaxis_title=f"Lieferdauer in Tagen (ab {max_days} Tagen zusammengefasst)",
                      yaxis_title="Anteil schlechter Bewertungen (%)",
                      xaxis=dict(dtick=5),
                      bargap=0.1,
                      legend=dict(orientation="h", y=-0.2),
                      width=800,
                      height=450)
    fig.show()
    return tabs


def question_3_point_1d(d, years=(2017, 2018)):

    display(year_overview(d, years))
    plot_duration_by_year(d, years)
    bad_by_day = plot_bad_by_days_and_by_year(d, years)

    rows, strat_by_year, dts = [], {}, {}
    for yr in years:
        dy = d[d["year"] == yr]
        crude = diff_states(dy)
        shares = dy.groupby("interstate")["bad_review"].mean()
        rows.append({"Kaufjahr": yr, "n": len(dy),
                     "Anteil_schlecht_innerhalb": shares[0], "Anteil_schlecht_zwischen": shares[1],
                     "Roh_pp": crude["diff"] * 100, "Roh_KI": _format_ci(crude)})
        strat = stratified_table(dy)    # Vergleich je Lieferdauergruppe in diesem Jahr
        strat_by_year[yr] = strat
        dts[yr] = difference_table(strat, crude)

    summary = pd.DataFrame(rows)
    display(summary)
    for yr, t in strat_by_year.items():
        print(f"\nKaufjahr {yr}: Vergleich je Lieferdauergruppe")
        display(t)

    plot_differences(dts, "Unterschied im Anteil schlechter Bewertungen nach Kaufjahr (zwischen − innerhalb),<br>95-%-KI")

    dist = pd.crosstab(d["year"], d["dur_group"], normalize="index").loc[list(years)]
    display(dist)
    return {"summary": summary, "stratified": strat_by_year, "duration_groups_by_year": dist, "bad_by_day": bad_by_day}