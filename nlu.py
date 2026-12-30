"""Lightweight Indonesian intent + slot baseline. No external AI service."""
import re
from decimal import Decimal
from functools import lru_cache
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

EXAMPLES = {
    "income": ["dapet uang jual barang", "dapat gaji", "masuk uang dari pelanggan", "terima pembayaran", "jualan pet laku", "pendapatan hasil freelance", "uang masuk", "dibayar pelanggan", "menerima honor", "hasil jualan"],
    "expense": ["beli kopi", "bayar makan", "keluar uang belanja", "jajan bakso", "beli bensin", "bayar internet", "ongkos ojek", "belanja kebutuhan", "bayar listrik", "pengeluaran"],
    "transfer": ["pindahin uang antar dompet", "transfer dari cash ke gopay", "pindah saldo rekening", "tarik tunai dari bank", "isi saldo dompet", "mutasi antar akun", "setor uang ke rekening"],
    "debt": ["pinjam uang", "bayar utang", "hutang ke supplier", "cicil pinjaman", "belum bayar barang", "bayar separuh sisanya utang", "piutang pelanggan", "pelanggan belum bayar", "bayar hutang"],
    "balance": ["saldo sekarang berapa", "berapa uang gw", "cek saldo", "saldo kas", "uang tersisa", "sisa uang berapa", "lihat saldo", "saldo dompet"],
    "report": ["laporan bulan ini", "total pengeluaran hari ini", "berapa pemasukan bulan ini", "rekap transaksi", "lihat laporan", "ringkasan keuangan", "berapa total belanja", "berapa laba", "laporan bisnis"],
    "correction": ["hapus transaksi kemarin", "ubah nominal", "koreksi catatan", "salah input", "batalkan transaksi", "edit transaksi", "hapus catatan"],
    "unknown": ["halo", "apa kabar", "selamat pagi", "ceritain dong", "cuaca hari ini", "terima kasih", "aku tidak tahu", "tolong", "apa itu uang"],
}
@lru_cache(maxsize=1)
def classifier():
    texts, labels = [], []
    for label, phrases in EXAMPLES.items():
        for phrase in phrases:
            variants = [phrase, "gw "+phrase, "tadi "+phrase] if label in ("income","expense","transfer","debt") else [phrase]
            texts.extend(variants); labels.extend([label]*len(variants))
    model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2,5), sublinear_tf=True), LogisticRegression(C=12, max_iter=500))
    return model.fit(texts, labels)

def amounts(s):
    s = s.lower()
    slang = {"goceng":5000, "ceban":10000, "goban":50000, "cepek":100000, "seceng":1000}
    found = [(m.start(), v) for k,v in slang.items() for m in re.finditer(r"\b"+k+r"\b",s)]
    pattern = r"(?<![\w.,])(?:rp\s*)?(\d+(?:[.,]\d+)*)(?:\s*(ribu|rb|k|juta|jt|miliar|milyar))?(?!\d)"
    for m in re.finditer(pattern,s):
        raw, suffix=m.group(1),m.group(2)
        # Indonesian thousands separators; decimal commas with suffix.
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+",raw): raw=raw.replace(".","")
        elif suffix and raw.count(",")==1: raw=raw.replace(",",".")
        elif "," in raw or "." in raw: continue
        multiplier={"ribu":1000,"rb":1000,"k":1000,"juta":1000000,"jt":1000000,"miliar":1000000000,"milyar":1000000000}.get(suffix,1)
        value=Decimal(raw)*multiplier
        if value==value.to_integral_value() and 0<value<=10**12: found.append((m.start(),int(value)))
    return [v for _,v in sorted(found)]

def parse(message):
    s=message.lower().strip()
    model=classifier()
    scores=model.predict_proba([s])[0]
    best=int(scores.argmax()); predicted=str(model.classes_[best]); score=float(scores[best])
    intent=predicted
    # Explicit intents take precedence over statistical suggestions.
    if re.search(r"\b(utang|hutang|piutang|pinjam|cicil|belum bayar|setengah|separuh)\b",s): intent="debt"
    elif re.search(r"\b(hapus|edit|koreksi|batalkan|ubah)\b",s): intent="correction"
    elif re.search(r"\b(transfer|pindah(?:in|kan)?|tarik tunai|top up|isi saldo)\b",s): intent="transfer"
    elif re.search(r"(berapa|cek|lihat|total|rekap|laporan|ringkasan)",s):
        intent="balance" if re.search(r"saldo|sisa uang",s) else "report"
    elif re.search(r"\b(beli|bayar|jajan|belanja|keluar|ongkos)\b",s): intent="expense"
    elif re.search(r"\b(dapet|dapat|terima|gaji|jual|jualan|masuk|dibayar)\b",s): intent="income"
    elif score<.50: intent="unknown"
    values=amounts(s)
    wallets=[w for w in ("gopay","dana","ovo","shopeepay","cash","tunai","bank") if re.search(r"\b"+w+r"\b",s)]
    category="Lainnya"
    for cat, pat in {"Makanan & minuman":"kopi|makan|bakso|jajan|minum","Transportasi":"bensin|ojek|ongkos|parkir","Persediaan":"stok|persediaan|pet","Utilitas":"internet|pulsa|listrik","Penjualan":"jual|pelanggan","Gaji":"gaji|honor"}.items():
        if re.search(pat,s): category=cat; break
    if intent=="income" and re.search(r"jual|pelanggan",s): category="Penjualan"
    workspace="business" if re.search(r"\b(bisnis|usaha|toko)\b",s) else "personal" if re.search(r"\b(pribadi|personal)\b",s) else None
    return {"intent":intent,"model_intent":predicted,"model_score":round(score,3),"amount":values[0] if len(values)==1 else None,"amount_candidates":values,"wallet":wallets[0] if len(wallets)==1 else None,"category":category,"workspace":workspace,"description":message.strip(),"needs_review":True}
