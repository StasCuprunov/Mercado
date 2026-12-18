import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from scipy import stats
from style import PASTELL

# display() zeigt Tabellen im Notebook an. Außerhalb von Jupyter wird einfach print() benutzt.
try:
    from IPython.display import display
except ImportError:
    display = print

# Zahlen in Tabellen mit Tausendertrennzeichen und 3 Nachkommastellen anzeigen
pd.options.display.float_format = "{:,.3f}".format


LABEL_NO, LABEL_YES = "ohne Nachricht", "mit Nachricht"
LABEL_ONTIME, LABEL_LATE = "pünktlich", "verspätet"
TEMPLATE = PASTELL
FARBEN = PASTELL.layout.colorway
MIN_N = 30


def message_table():
    # Verbindet service_observation mit der Verspätung aus der Bestelltabelle.
    #
    # Aus der Bestelltabelle werden nur order_id, die Verspätung und die Kundenkennung (nur fürs Clustern) benötigt.
    # Rückgabe: (Analysetabelle, kleine Tabelle mit der Anzahl der Zeilen nach jedem Schritt)

    # Service-Daten laden: eine Zeile je Bestellung
    service = pd.read_parquet(Path.cwd() / "cleaned_data" / "service_observation.parquet", columns=["order_id", "service_start_at", "automatic_notice", "complaint_7d"])
    # Bestelltabelle laden: nur die Spalten, die für die Verspätung (und das Clustern) gebraucht werden
    orders = pd.read_parquet(Path.cwd() / "merged_data" / "merged_orders_table.parquet", columns=["order_id", "customer_unique_id", "order_delivered_customer_date", "order_estimated_delivery_date"])

    # Sicherheitsprüfung: Jede Bestellung darf in beiden Tabellen nur einmal vorkommen (sonst vervielfacht der Join Zeilen)
    assert service["order_id"].is_unique, "order_id in service_observation nicht eindeutig"
    assert orders["order_id"].is_unique, "order_id in der Bestelltabelle nicht eindeutig"
    # Plausibilität: Nachricht und Beschwerde sind 0/1-Merkmale
    assert service["automatic_notice"].isin([0, 1]).all() and service["complaint_7d"].isin([0, 1]).all()

    # Verspätung: Kalendertag der Lieferung liegt NACH dem zugesagten Liefertag
    # .dt.normalize() setzt die Uhrzeit auf 00:00, so werden nur die Tage verglichen.
    delivered = pd.to_datetime(orders["order_delivered_customer_date"]).dt.normalize()
    estimated = pd.to_datetime(orders["order_estimated_delivery_date"]).dt.normalize()
    # 1 = verspätet, 0 = pünktlich; fehlt eines der beiden Daten, bleibt die Verspätung unbestimmt (NaN)
    orders["delay"] = np.where(delivered.notna() & estimated.notna(), (delivered > estimated).astype(float), np.nan)

    # Schritt für Schritt verknüpfen und nach jedem Schritt merken, wie viele Zeilen übrig sind
    steps = [("Zeilen in service_observation", service)]
    d = service.merge(orders[["order_id", "customer_unique_id", "delay"]], on="order_id", how="inner")
    steps.append(("... nach Verknüpfung mit der Bestelltabelle (order_id)", d))
    assert d["order_id"].is_unique and len(d) <= len(service), "Join hat Zeilen vervielfacht"
    d = d[d["delay"].notna()].copy()
    steps.append(("... mit bestimmbarer Verspätung", d))

    # Merkmale als ganze Zahlen (0/1) und als lesbarer Text für Tabellen und Grafiken
    d["delay"] = d["delay"].astype(int)
    d["automatic_notice"] = d["automatic_notice"].astype(int)
    d["complaint_7d"] = d["complaint_7d"].astype(int)
    d["service_start_at"] = pd.to_datetime(d["service_start_at"])
    d["notice_label"] = np.where(d["automatic_notice"] == 1, LABEL_YES, LABEL_NO)
    d["delay_label"] = np.where(d["delay"] == 1, LABEL_LATE, LABEL_ONTIME)

    steps_table = pd.DataFrame({"Schritt": [s for s, _ in steps],
                                "Bestellungen": [len(x) for _, x in steps]})
    return d, steps_table


# Statistikberechnungen

def cluster_ols(y, X, groups):# mittels KI erstellt
    # Lineare Regression mit clusterrobusten Standardfehlern (Bestellungen desselben Kunden zählen als eine Gruppe).
    #
    # Rückgabe: Koeffizienten, deren Standardfehler und die Anzahl der Cluster (= Kunden).
    X = np.asarray(X, float)                         # Eingaben in Zahlenfelder (Kommazahlen) umwandeln
    y = np.asarray(y, float)
    n, k = X.shape                                   # n = Anzahl Beobachtungen, k = Anzahl Koeffizienten
    xtx_inv = np.linalg.pinv(X.T @ X)                # Baustein der Regressionsformel: (X'X)^-1
    beta = xtx_inv @ X.T @ y                         # geschätzte Koeffizienten (bei einer 0/1-Variablen: Mittelwerte)
    resid = y - X @ beta                             # Abweichung jedes Falls vom Schätzwert

    codes, _ = pd.factorize(np.asarray(groups))      # jedem Kunden eine Nummer geben
    g = codes.max() + 1                              # Anzahl der Kunden (Cluster)
    s = np.zeros((g, k))                             # leere Matrix: eine Zeile je Kunde
    np.add.at(s, codes, X * resid[:, None])          # Abweichungen je Kunde aufsummieren
    # Varianz mit Korrekturfaktor für die Anzahl Cluster und Beobachtungen (sog. "CR1")
    v = (g / (g - 1)) * ((n - 1) / (n - k)) * xtx_inv @ (s.T @ s) @ xtx_inv
    return beta, np.sqrt(np.diag(v)), g              # Standardfehler = Wurzel aus der Diagonale der Varianzmatrix


def _ci(b, se, g, level=0.95):# mittels KI erstellt
    # Aus einem Schätzwert `b` und seinem Standardfehler `se` das 95-%-Konfidenzintervall und den p-Wert berechnen.
    t = stats.t.ppf(1 - (1 - level) / 2, g - 1)                       # Faktor für das KI (ca. 1,96)
    p = 2 * stats.t.sf(abs(b / se), g - 1) if se > 0 else np.nan      # p-Wert (zweiseitig); NaN, falls se = 0
    return b - t * se, b + t * se, p                                  # untere Grenze, obere Grenze, p-Wert


def share_table(data, by, outcome):# mittels KI
    # Tabelle: Für jede Gruppe (Spalte `by`) die Anzahl, die Zahl der Fälle mit outcome = 1, deren Anteil und das KI.
    rows = []
    for key, grp in data.groupby(by):# für jede Gruppe: Name (key) und Teiltabelle (grp)
        # Der Mittelwert einer 0/1-Spalte ist genau der Anteil der Einsen -> Anteil + Standardfehler
        b, se, g = cluster_ols(grp[outcome], np.ones((len(grp), 1)), grp["customer_unique_id"])
        lo, hi, _ = _ci(b[0], se[0], g)                               # KI des Anteils (p-Wert wird hier nicht gebraucht)
        rows.append({by: key, "n": len(grp), "n_ja": int(grp[outcome].sum()),
                     "Anteil": b[0], "KI_unten": max(lo, 0), "KI_oben": min(hi, 1)})   # Anteil bleibt zwischen 0 und 1
    return pd.DataFrame(rows)


def diff_binary(data, x, outcome, adjust=None):
    # Unterschied im Anteil von `outcome` zwischen x = 1 und x = 0 (x - Gruppe 1 MINUS Gruppe 0), als Anteil (nicht in %).
    #
    # adjust: optional der Name einer 0/1-Spalte (hier "delay"). Dann wird der Unterschied "bereinigt": Es werden nur
    # Bestellungen mit gleicher Verspätung verglichen und das zu EINER Zahl zusammengefasst.
    #
    # Rückgabe: Differenz, 95-%-KI (unten/oben) und p-Wert.
    X = [np.ones(len(data)), data[x].values]                              # Spalte 1: lauter Einsen, Spalte 2: Merkmal x (0/1)
    if adjust is not None:
        X += [data[adjust].values.astype(float)]                          # zusätzliche Spalte: Verspätung (0/1)
    b, se, g = cluster_ols(data[outcome], np.column_stack(X), data["customer_unique_id"])
    lo, hi, p = _ci(b[1], se[1], g)                                       # b[1] = Koeffizient von x = die Differenz
    return {"diff": b[1], "KI_unten": lo, "KI_oben": hi, "p": p}


def _fmt_ci(res):
    # KI als Text in Prozentpunkten formatieren, z. B. [+8,29; +10,56].
    return f"[{res['KI_unten'] * 100:+.2f}; {res['KI_oben'] * 100:+.2f}]"


def _sorted(tab, col, order):
    # Tabelle nach einer festen Reihenfolge der Gruppen sortieren (z. B. erst "ohne", dann "mit")
    pos = {v: i for i, v in enumerate(order)}
    return tab.sort_values(col, key=lambda s: s.map(pos)).reset_index(drop=True)


def explained_label(crude, adjusted):
    # Wie viel vom ursprünglichen Unterschied (aus a) verschwindet, wenn man die Verspätung berücksichtigt?
    #
    # erklärter Anteil = 1 - (bereinigte Differenz / rohe Differenz)
    # Richtwerte: ab 80 % = weitgehend/vollständig erklärt, 20 bis 80 % = teilweise, unter 20 % = kaum.
    # Die Grenzen sind eine Orientierung, kein Naturgesetz. Entscheidend ist die inhaltliche Begründung.
    # Werte über 100 % bedeuten: Der bereinigte Unterschied hat das umgekehrte Vorzeichen wie der rohe.
    if crude == 0:                                   # bei Rohdifferenz 0 kann man nicht durch 0 teilen
        return np.nan, "nicht bestimmbar"
    share = 1 - adjusted / crude
    label = "weitgehend/vollständig" if share >= 0.8 else "teilweise" if share >= 0.2 else "kaum"
    if share > 1:
        label += " (bereinigter Unterschied hat umgekehrtes Vorzeichen)"
    return share, label



def plot_nested(tab, x, title, inner_name, xlabel=None, width=650, inner_color=None):
    # Säulendiagramm mit Absolutzahlen.

    inner_color = FARBEN[1] if inner_color is None else inner_color
    labels = tab[x].astype(str)                                           # Gruppennamen als Text
    # Sehr kleine Säulen (unter 15 % der größten): beide Zahlen in EINE Beschriftung, sonst überlagern sie sich
    small = (tab["n"] < 0.15 * tab["n"].max()).tolist()
    fig = go.Figure()
    # Äußere Säule: alle Bestellungen
    fig.add_bar(x=labels,
                y=tab["n"],
                width=0.6,
                name="alle Bestellungen",
                marker_color=FARBEN[0],
                opacity=0.35,
                text=[f"{n:,}<br>davon {inner_name}: {nb:,} ({a:.1%})" if sm else f"{n:,}"
                      for n, nb, a, sm in zip(tab["n"], tab["n_ja"], tab["Anteil"], small)],
                textposition="outside",
                hovertemplate="%{x}<br>alle Bestellungen: %{y:,}<extra></extra>")
    # Innere Säule: davon mit dem Merkmal, mit Anzahl und Anteil als Beschriftung
    fig.add_bar(x=labels,
                y=tab["n_ja"],
                width=0.6,
                name=f"davon {inner_name}",
                marker_color=inner_color,
                text=["" if sm else f"{int(n):,}<br>({a:.1%})"
                      for n, a, sm in zip(tab["n_ja"], tab["Anteil"], small)],
                textposition="outside",
                customdata=tab["Anteil"] * 100,
                hovertemplate="%{x}<br>" + inner_name + ": %{y:,} (%{customdata:.1f} %)<extra></extra>")
    # barmode="overlay": die Säulen werden übereinandergelegt statt nebeneinander
    fig.update_layout(barmode="overlay",
                      title=title,
                      template=TEMPLATE,
                      xaxis_title=xlabel,
                      yaxis_title="Anzahl Bestellungen",
                      yaxis_range=[0, tab["n"].max() * 1.15],
                      legend=dict(orientation="h", y=-0.15), width=width, height=480)
    fig.show()


def plot_shares(tab, x, title, inner_name, xlabel=None, width=650, inner_color=None):
    # Säulendiagramm mit Anteilen in Prozent.
    # Mit 95-%-Konfidenzintervalle angezeigt.

    labels = tab[x].astype(str)
    color = FARBEN[1] if inner_color is None else inner_color

    fig = go.Figure()

    fig.add_bar(
        x=labels,
        y=tab["Anteil"],
        name=f"Anteil mit {inner_name.lower()}",
        marker_color=color,
        text=[f"{a:.1%}" for a in tab["Anteil"]],
        textposition="outside",
        error_y=dict(
            type="data",
            symmetric=False,
            array=tab["KI_oben"] - tab["Anteil"],
            arrayminus=tab["Anteil"] - tab["KI_unten"]
        ),
        customdata=tab[["n", "n_ja"]].to_numpy(),
        hovertemplate=(
            "%{x}<br>"
            "Anteil: %{y:.1%}<br>"
            "Alle Bestellungen: %{customdata[0]:,}<br>"
            f"Mit {inner_name.lower()}: " + "%{customdata[1]:,}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        title=title,
        template=TEMPLATE,
        xaxis_title=xlabel,
        yaxis_title=f"Anteil mit {inner_name.lower()}",
        yaxis_tickformat=".0%",
        yaxis_range=[0, min(1.0, max(tab["KI_oben"].max() * 1.2, 0.1))],
        width=width,
        height=480
    )

    fig.show()



def plot_differences(dt, title):
    # Differenz-Grafik: Unterschied in Prozentpunkten mit 95-%-KI als Strich.
    # Liegt die 0 NICHT im Strich, ist der Unterschied nicht nur Zufall. Die Linie bei 0 bedeutet "kein Unterschied".
    fig = go.Figure(go.Bar(
        x=dt["label"], y=dt["diff"], marker_color=[FARBEN[3], FARBEN[3]] + [FARBEN[1]] * (len(dt) - 2),   # grau = gesamt, Rosé = je Gruppe
        error_y=dict(type="data", symmetric=False, array=dt["hi"] - dt["diff"], arrayminus=dt["diff"] - dt["lo"]),
        text=[f"{v:+.1f} pp" for v in dt["diff"]], textposition="outside",
        hovertemplate="%{x}<br>Differenz: %{y:+.2f} pp<extra></extra>"))
    fig.add_hline(y=0, line_color="black", line_width=1)                  # Nulllinie = kein Unterschied
    fig.update_layout(template=TEMPLATE, title=title, yaxis_title="Differenz in Prozentpunkten", width=800, height=450)
    fig.show()



def question_3_point_2a(d):
    # a) Anteil der Bestellungen mit mindestens einer Beschwerde: mit Nachricht gegenüber ohne Nachricht.
    #    Jede Bestellung zählt als ein Fall.

    # Anteil mit Beschwerde je Gruppe (mit KI) in fester Reihenfolge: erst ohne, dann mit Nachricht
    tab = _sorted(share_table(d, "notice_label", "complaint_7d"), "notice_label", [LABEL_NO, LABEL_YES])
    res = diff_binary(d, "automatic_notice", "complaint_7d")                  # Differenz (mit minus ohne) mit KI und p-Wert

    # Kontrollrechnung: Nur die ERSTE Bestellung jedes Kunden verwenden. So kommt jeder Kunde nur einmal vor,
    # und es gibt keine Abhängigkeit durch Mehrfachbesteller. Kommt etwas Ähnliches heraus, ist das Ergebnis stabil.
    first = d.sort_values(["service_start_at", "order_id"]).drop_duplicates("customer_unique_id")
    res_first = diff_binary(first, "automatic_notice", "complaint_7d")

    display(tab)                                                              # Tabelle: n, Beschwerden, Anteil und KI je Gruppe
    print(f"Differenz (mit − ohne Nachricht): {res['diff'] * 100:+.2f} pp, 95-%-KI {_fmt_ci(res)}, "
          f"p = {res['p']:.2g} (clusterrobust)")
    print(f"Sensitivität (nur 1. Bestellung je Kunde, n={len(first):,}): {res_first['diff'] * 100:+.2f} pp, "
          f"KI {_fmt_ci(res_first)}")

    plot_nested(tab, "notice_label", "Bestellungen nach Nachricht: alle und davon mit Beschwerde", "Beschwerde")
    plot_shares(tab, "notice_label", "Beschwerdeanteil mit und ohne Nachricht", "Beschwerde")
    return {"table": tab, "diff": res, "diff_first_order_only": res_first}


def question_3_point_2b(d):
    # b) Hängt der Nachrichtenversand mit Verspätungen zusammen? Hängen Beschwerden mit Verspätungen zusammen?
    #    Beide Fragen werden mit Anteilen je Gruppe (pünktlich/verspätet) beantwortet.
    order = [LABEL_ONTIME, LABEL_LATE]                                        # feste Reihenfolge: erst pünktlich, dann verspätet
    print(f"Anteil verspäteter Lieferungen insgesamt: {d['delay'].mean():.1%} ({int(d['delay'].sum()):,} von {len(d):,})")

    # Teil 1: Anteil der Bestellungen MIT Nachricht, getrennt nach pünktlich/verspätet
    tab_notice = _sorted(share_table(d, "delay_label", "automatic_notice"), "delay_label", order)
    res_notice = diff_binary(d, "delay", "automatic_notice")                  # Differenz (verspätet minus pünktlich)
    display(tab_notice)
    print(f"Nachrichtenanteil: verspätet − pünktlich = {res_notice['diff'] * 100:+.2f} pp, "
          f"95-%-KI {_fmt_ci(res_notice)}, p = {res_notice['p']:.2g}")
    plot_nested(tab_notice, "delay_label", "Lieferungen: alle und davon mit Nachricht", "Nachricht", inner_color=FARBEN[2])                                # Nachricht = Grün, Beschwerde = Rosé
    plot_shares(tab_notice, "delay_label", "Nachrichtenanteil nach Verspätung", "Nachricht", inner_color=FARBEN[2])

    # Teil 2: Anteil der Bestellungen MIT Beschwerde, getrennt nach pünktlich/verspätet
    tab_complaint = _sorted(share_table(d, "delay_label", "complaint_7d"), "delay_label", order)
    res_complaint = diff_binary(d, "delay", "complaint_7d")
    display(tab_complaint)
    print(f"Beschwerdeanteil: verspätet − pünktlich = {res_complaint['diff'] * 100:+.2f} pp, "
          f"95-%-KI {_fmt_ci(res_complaint)}, p = {res_complaint['p']:.2g}")
    plot_nested(tab_complaint, "delay_label", "Lieferungen: alle und davon mit Beschwerde", "Beschwerde")
    plot_shares(tab_complaint, "delay_label", "Beschwerdeanteil nach Verspätung", "Beschwerde")
    return {"notice_by_delay": tab_notice, "diff_notice": res_notice,
            "complaint_by_delay": tab_complaint, "diff_complaint": res_complaint}


def stratified_table(d):
    # Vergleich "mit minus ohne Nachricht" getrennt für pünktliche und verspätete Lieferungen.
    #
    # Pro Gruppe: Anzahl und Beschwerdeanteil je Nachrichten-Gruppe sowie die Differenz in Prozentpunkten mit KI und p-Wert.
    rows = []
    for key in [LABEL_ONTIME, LABEL_LATE]:
        grp = d[d["delay_label"] == key]                                      # nur Lieferungen dieser Gruppe
        n_no, n_yes = (grp["automatic_notice"] == 0).sum(), (grp["automatic_notice"] == 1).sum()
        row = {"delay_label": key, "n_ohne": n_no, "n_mit": n_yes,
               "Anteil_ohne": grp.loc[grp["automatic_notice"] == 0, "complaint_7d"].mean(),
               "Anteil_mit": grp.loc[grp["automatic_notice"] == 1, "complaint_7d"].mean()}
        if min(n_no, n_yes) >= MIN_N:                                         # nur auswerten, wenn beide Gruppen genug Fälle haben
            r = diff_binary(grp, "automatic_notice", "complaint_7d")
            row.update({"Diff_pp": r["diff"] * 100, "KI_unten_pp": r["KI_unten"] * 100,
                        "KI_oben_pp": r["KI_oben"] * 100, "p": r["p"]})
        rows.append(row)
    return pd.DataFrame(rows)


def question_3_point_2c(d):
    # c) Gleicher Vergleich wie in a) (Beschwerdeanteil mit vs. ohne Nachricht), aber getrennt für pünktliche und
    #    verspätete Lieferungen.
    #
    # Idee: Nach verspäteten Lieferungen wird häufiger eine Nachricht geschickt UND häufiger beschwert. Dadurch können
    # Nachricht und Beschwerde zusammenhängen, ohne dass die Nachricht die Beschwerde auslöst. Vergleicht man nur
    # Lieferungen mit gleicher Verspätung, fällt dieser Einfluss weg.

    # 1) Vergleich innerhalb von pünktlich und verspätet
    strat = stratified_table(d)
    display(strat)

    # 2) Rohdifferenz (wie a) und bereinigte Differenz (Verspätung berücksichtigt) mit KI
    crude = diff_binary(d, "automatic_notice", "complaint_7d")
    adj = diff_binary(d, "automatic_notice", "complaint_7d", adjust="delay")
    share, label = explained_label(crude["diff"], adj["diff"])
    print(f"Rohdifferenz (wie a):     {crude['diff'] * 100:+.2f} pp  KI {_fmt_ci(crude)}")
    print(f"Bereinigt (Verspätung):   {adj['diff'] * 100:+.2f} pp  KI {_fmt_ci(adj)}")
    print(f"→ Durch die Verspätung erklärter Anteil des Rohunterschieds: {share:.0%}  ⇒ {label} erklärt")

    # 3) Grafiken 1 und 2: je Gruppe (pünktlich / verspätet) eine eigene Grafik mit den beiden Nachrichten-Gruppen
    for key in [LABEL_ONTIME, LABEL_LATE]:
        grp = d[d["delay_label"] == key]
        tab = _sorted(share_table(grp, "notice_label", "complaint_7d"), "notice_label", [LABEL_NO, LABEL_YES])
        plot_nested(tab, "notice_label", f"{key.capitalize()}e Lieferungen: alle und davon mit Beschwerde", "Beschwerde")
        plot_shares(tab, "notice_label", f"Beschwerdeanteil bei {key}en Lieferungen", "Beschwerde")

    # 5) Grafik 3: Differenzen in Prozentpunkten mit KI (gesamt roh, gesamt bereinigt, pünktlich, verspätet)
    rows = [{"label": "gesamt<br>roh (wie a)", "diff": crude["diff"] * 100,
             "lo": crude["KI_unten"] * 100, "hi": crude["KI_oben"] * 100},
            {"label": "gesamt<br>bereinigt", "diff": adj["diff"] * 100,
             "lo": adj["KI_unten"] * 100, "hi": adj["KI_oben"] * 100}]
    for _, r in strat.dropna(subset=["Diff_pp"]).iterrows():                  # Gruppen mit zu wenig Fällen entfallen (kein Diff_pp)
        rows.append({"label": r["delay_label"], "diff": r["Diff_pp"], "lo": r["KI_unten_pp"], "hi": r["KI_oben_pp"]})
    plot_differences(pd.DataFrame(rows), "Beschwerdeanteil: mit − ohne Nachricht, 95-%-KI")
    return {"stratified": strat, "crude": crude, "adjusted": adj, "explained_share": share, "explained": label}