# Setup VPS (NAT, 2 vCPU, 2 GB RAM, 30 GB NVMe)

## Kenapa Cloudflare Tunnel

VPS NAT biasanya berbagi IPv4 dan hanya memberi rentang port tertentu, jadi port 80/443 sering tidak
tersedia. `cloudflared` membuka koneksi keluar ke Cloudflare, sehingga `lauca.aryaseptian.my.id`
bisa diakses lewat HTTPS tanpa membuka port apa pun. Gratis.

## Anggaran memori

| Komponen | Perkiraan RAM |
|---|---|
| llama.cpp + Qwen3-1.7B Q4_K_M (file 1,1 GB, konteks 2048) | 1,3–1,5 GB |
| Gateway FastAPI | 60–100 MB |
| cloudflared | 30–50 MB |
| OS + Docker | 200–300 MB |

Ketat untuk 2 GB, jadi **wajib swap 2 GB**. Kalau sering kehabisan memori atau terlalu lambat, pakai
Qwen3-0.6B Q4_K_M (sekitar 0,4 GB) untuk demo publik dan simpan 1.7B untuk laptop. Kecepatan 2 vCPU
harus diukur sendiri (catat di `docs/experiments.md`); untuk satu pengguna sekaligus biasanya cukup.

## Langkah

```bash
# 1. Dasar (Ubuntu/Debian)
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
curl -fsSL https://get.docker.com | sh

# 2. Kode
sudo git clone https://github.com/aryasep-a/Lauca.git /opt/lauca && cd /opt/lauca/serve
sudo cp .env.example .env && sudo nano .env

# 3. Model awal (base Qwen3, sebelum ada rilis Lauca)
sudo mkdir -p models state
sudo curl -L -o models/current.gguf \
  https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf

# 4. Cloudflare Tunnel
#   - Pindahkan nameserver aryaseptian.my.id ke Cloudflare (gratis) di panel registrar .my.id
#   - Cloudflare Zero Trust → Networks → Tunnels → Create → salin token ke CLOUDFLARE_TUNNEL_TOKEN
#   - Public hostname: lauca.aryaseptian.my.id → http://gateway:8000

# 5. Jalankan
sudo docker compose up -d --build
curl -s localhost:8000/health   # atau https://lauca.aryaseptian.my.id/health

# 6. Cron
sudo crontab -e
# 0 * * * *  cd /opt/lauca/serve && ./update_model.sh >> update.log 2>&1
# 0 1 * * 0  cd /opt/lauca/serve && ./upload_feedback.sh >> feedback.log 2>&1
```

Gateway port 8000 tidak dipublikasikan ke host; akses hanya lewat tunnel. Untuk tes lokal di VPS
tambahkan `ports: ["127.0.0.1:8000:8000"]` pada service `gateway`.

## Keamanan

- Isi `API_KEYS` kalau ingin API tertutup; UI web publik tetap butuh kunci jika diisi.
- Aktifkan Cloudflare rate limiting / Bot Fight Mode sebagai lapisan tambahan.
- Backup `state/lauca.sqlite` (berisi percakapan). Jangan simpan percakapan tanpa izin lebih lama dari
  perlu; hapus berkala baris `consent = 0`.
