"""Generate reproducible synthetic Indonesian intent data with disjoint template groups."""
import json, random
from pathlib import Path
ROOT = Path(__file__).parent

# Each template family belongs to exactly one split. All text is fictional.
TEMPLATES = {
"income": {
"train":["gajian {amount} dari kerja","terima uang {amount} hasil {sale}","jualan {sale} laku {amount}","uang masuk {amount} dari klien","dapet bayaran {amount} tadi","pemasukan {amount} dari {sale}"],
"validation":["honor proyek cair {amount}","pelanggan setoran penjualan {amount}"],
"test":["fee freelance udh cair {amount}","order {sale} lunas masuk {amount}","terima hasil dagang {amount}"]},
"expense":{
"train":["beli {item} {amount} pake {wallet}","bayar {item} {amount}","jajan habis {amount}","keluar {amount} buat {item}","belanja {item} senilai {amount}","ongkos {item} {amount}"],
"validation":["duit kepake {amount} buat {item}","tadi ngeluarin {amount} untuk {item}"],
"test":["tadi abis {amount} buat {item}","gw ngopi keluar {amount}","bayar tagihan {item} via {wallet} {amount}"]},
"transfer":{
"train":["transfer {amount} dari cash ke {wallet}","pindahin saldo {amount} ke bank","top up {wallet} {amount}","tarik tunai {amount} dari rekening","mutasi antar dompet {amount}","setor kas {amount} ke rekening sendiri"],
"validation":["isi saldo {wallet} dari bank {amount}","pindahkan {amount} antar akun sendiri"],
"test":["geser duit {amount} dari bank ke dompet sendiri","transfer antar rekening milik gw {amount}","cash out {wallet} {amount} ke kas"]},
"debt":{
"train":["pinjam uang {amount}","bayar utang {amount} ke teman","pelanggan belum bayar {amount}","beli stok {amount} baru bayar setengah","ada piutang {amount} dari pembeli","cicil pinjaman {amount}"],
"validation":["hutang supplier nambah {amount}","tagihan pelanggan belum lunas {amount}"],
"test":["barang {item} ngutang {amount}","customer masih punya tunggakan {amount}","lunasi hutang {amount}"]},
"balance":{
"train":["saldo gw berapa","cek saldo {wallet}","sisa uang gw berapa","lihat saldo kas","berapa duit tersisa di rekening","saldo bisnis sekarang"],
"validation":["berapa sisa dana di {wallet}","cek posisi uang sekarang"],
"test":["duit gw sekarang sisa brp","uang tersedia di {wallet} berapa","kas saat ini berapa sisanya"]},
"report":{
"train":["laporan bulan ini","rekap pemasukan minggu ini","total pengeluaran hari ini","lihat laporan bisnis","ringkasan transaksi","total belanja {period}"],
"validation":["berapa jumlah uang keluar {period}","tampilkan rekap arus kas"],
"test":["pengeluaran {period} totalnya brp","mau lihat ringkasan uang masuk dan keluar","rekap seluruh transaksi toko"]},
"correction":{
"train":["hapus transaksi tadi","koreksi catatan {item}","ubah nominal {amount}","batalkan input terakhir","edit transaksi {item}","salah input transaksi"],
"validation":["nominalnya keliru tolong ganti","hapus pencatatan terakhir"],
"test":["yang tadi salah tolong batalin","catatan {item} pengen gw revisi","koreksi angka jadi {amount}"]},
"unknown":{
"train":["halo apa kabar","cuaca hari ini gimana","ceritain sejarah komputer","selamat pagi","terimakasih ya","apa arti kata itu"],
"validation":["besok sekolah jam berapa","jelasin cara kerja ai"],
"test":["berapa umur bumi","tolong bikin pantun","apa rekomendasi buku sains"]}}
VALUES={
"amount":["4rb","15 ribu","Rp150.000","1,5 juta","goceng","25000","120k","2 juta"],
"item":["kopi","bensin","pulsa","alat tulis","listrik","roti","transport","stok"],
"sale":["buku","desain","barang","jasa","produk","kerajinan","alat tulis","makanan"],
"wallet":["gopay","dana","ovo","cash","bank","shopeepay"],
"period":["hari ini","minggu ini","bulan ini","kemarin"],
}
# Distinct directives and phrasing across splits, no train/test sharing of exact texts.
def generate():
    rng=random.Random(142)
    rows=[]; seen=set()
    for label, splits in TEMPLATES.items():
        for split, templates in splits.items():
            for idx, pattern in enumerate(templates):
                group=f"{label}:{split}:{idx}"
                for i in range(24 if split=="train" else 10):
                    payload={key:rng.choice(values) for key,values in VALUES.items()}
                    text=pattern.format(**payload)
                    prefix=rng.choice(["","gw ","aku ","barusan ","tolong "])
                    # Only augment train with conversational prefixes.
                    if split=="train" and rng.random()<0.6: text=prefix+text
                    if text in seen: continue
                    seen.add(text)
                    rows.append(dict(text=text,intent=label,split=split,group=group))
    rng.shuffle(rows)
    return rows

def main():
    rows=generate()
    for split in ("train","validation","test"):
        data=[r for r in rows if r["split"]==split]
        (ROOT/f"{split}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in data))
        print(split,len(data))
    assert len({r["text"] for r in rows})==len(rows)
if __name__=="__main__": main()
