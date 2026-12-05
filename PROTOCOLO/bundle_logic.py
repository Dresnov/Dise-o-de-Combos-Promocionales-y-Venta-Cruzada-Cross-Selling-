import numpy as np
import pandas as pd
from scipy.stats import hypergeom

MIN_COOC = 3  # co-ocurrencias minimas para que el lift cuente en el puntaje


def metricas_base(art, id_base, alpha=0.6):
    """Metricas de afinidad entre un producto base y todos los demas productos."""
    pos = art["pos"][id_base]
    ids = np.array(art["ids"])
    C = art["cooc"]
    N = int(art["N"])
    n_b = float(C[pos, pos])
    n_c = np.diag(C).astype(float)
    n_bc = C[pos, :].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        conf = n_bc / n_b
        sup_c = n_c / N
        lift = np.where(sup_c > 0, conf / sup_c, 0.0)
        conv = np.where(conf < 1, (1 - sup_c) / (1 - conf), np.inf)
    pval = hypergeom.sf(n_bc.astype(int) - 1, N, int(n_b), n_c.astype(int))
    sim = art["sim"][pos, :]
    lift_norm = np.where(
        n_bc >= MIN_COOC,
        np.clip((lift - 1) / max(art["lift_ref"] - 1, 1e-9), 0, 1),
        0.0,
    )
    svd_norm = np.clip(sim, 0, 1)
    score = alpha * lift_norm + (1 - alpha) * svd_norm
    df = pd.DataFrame({
        "id_acompanante": ids,
        "n_pares": n_bc.astype(int),
        "soporte": n_bc / N,
        "confianza": conf,
        "lift": lift,
        "conviccion": conv,
        "p_valor": pval,
        "sim_svd": sim,
        "score": score,
    })
    df = df[df["id_acompanante"] != id_base]
    return df.reset_index(drop=True)


def recomendar_combos(art, id_base, k=5, descuento=0.10, aceptacion=0.10,
                      alpha=0.6, margen_min=0.15):
    """Top-k acompanantes para un producto base, con precio del paquete y
    proyeccion del incremento del ticket (1 unidad de cada producto)."""
    cat = art["catalogo"]
    N = int(art["N"])
    pos = art["pos"][id_base]
    n_b = float(art["cooc"][pos, pos])
    m = metricas_base(art, id_base, alpha)
    info = cat[["nombre", "categoria", "precio_ref", "margen_pct"]].rename(
        columns={"nombre": "acompanante", "precio_ref": "precio_acomp",
                 "margen_pct": "margen_acomp"})
    m = m.merge(info, left_on="id_acompanante", right_index=True, how="left")
    pb = float(cat.loc[id_base, "precio_ref"])
    cb = pb * (1 - float(cat.loc[id_base, "margen_pct"]))
    pc = m["precio_acomp"]
    cc = pc * (1 - m["margen_acomp"])
    m["precio_individual"] = pb + pc
    m["precio_paquete"] = m["precio_individual"] * (1 - descuento)
    m["margen_paquete"] = (m["precio_paquete"] - cb - cc) / m["precio_paquete"]
    paq, n_bc = m["precio_paquete"], m["n_pares"]
    # Ordenes con base y SIN acompanante: venta incremental
    # Ordenes con ambos: solo canibalizacion por el descuento
    m["delta_ingreso"] = aceptacion * ((n_b - n_bc) * (paq - pb) + n_bc * (paq - pb - pc))
    m["delta_margen"] = aceptacion * ((n_b - n_bc) * (paq - pb - cc) + n_bc * (paq - pb - pc))
    m["delta_ticket_ordenes_base"] = m["delta_ingreso"] / max(n_b, 1)
    m["delta_ticket_global"] = m["delta_ingreso"] / N
    pares = art["reglas_fp"]
    m["en_fpgrowth"] = [(id_base, c) in pares for c in m["id_acompanante"]]
    m = m[m["margen_paquete"] >= margen_min]
    m = m.sort_values(["score", "delta_margen"], ascending=False).head(k)
    return m.reset_index(drop=True)


def resumen_base(art, id_base):
    cat = art["catalogo"]
    pos = art["pos"][id_base]
    return {
        "nombre": cat.loc[id_base, "nombre"],
        "categoria": cat.loc[id_base, "categoria"],
        "precio_ref": float(cat.loc[id_base, "precio_ref"]),
        "margen_pct": float(cat.loc[id_base, "margen_pct"]),
        "ordenes_con_base": int(art["cooc"][pos, pos]),
        "ticket_con_base": float(art["ticket_con_producto"].get(id_base, np.nan)),
        "ticket_global": float(art["ticket_global"]),
    }
