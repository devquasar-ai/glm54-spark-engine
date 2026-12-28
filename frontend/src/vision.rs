//! Images (docs/HOW-IT-WORKS.md, "Images"). An image part of a request becomes a marker in the rendered prompt,
//! `<|image|>HASH:HxW;`, which the session table compares as text like everything else and turns into H x W prompt ids; the
//! encoder's rows go to a file named by the hash, where the engine reads them. The encoder (tools/vision/encoder.py) is a program
//! on a pipe, started for the first image and ended when none came for a while.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

pub const IMAGE_TOKEN: &str = "<|image|>";
pub const IMAGE_ID: u32 = 154854;
const ROW_BYTES: usize = 6144 * 2;
const MIN_ROWS: u32 = 16;
const MAX_ROWS: u32 = 16384;
const MAX_IMAGE: usize = 32 << 20;
/// Starting the encoder and one image, at most.
const TIMEOUT: Duration = Duration::from_secs(90);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub hash: u64,
    pub h: u32,
    pub w: u32,
}

impl Image {
    pub fn rows(&self) -> usize {
        (self.h * self.w) as usize
    }
    pub fn marker(&self) -> String {
        format!("{IMAGE_TOKEN}{:016x}:{}x{};", self.hash, self.h, self.w)
    }
    /// The marker `text` begins with, and its length.
    pub fn parse(text: &str) -> Option<(Image, usize)> {
        let s = text.strip_prefix(IMAGE_TOKEN)?;
        let s = s.get(..s.char_indices().take(32).take_while(|(_, c)| *c != ';').map(|(i, c)| i + c.len_utf8()).last()?)?;
        let (hash, hw) = s.split_once(':')?;
        let (h, w) = hw.split_once('x')?;
        let im = Image { hash: u64::from_str_radix(hash, 16).ok()?, h: h.parse().ok()?, w: w.parse().ok()? };
        let n = im.h.checked_mul(im.w)?;
        let m = im.marker();
        ((MIN_ROWS..=MAX_ROWS).contains(&n) && text.starts_with(&m)).then_some((im, m.len()))
    }
}

/// The markers in `text` of the request's own images: (first byte, end, image). Anything else that looks like one is text.
pub fn markers(text: &str, images: &[Image]) -> Vec<(usize, usize, Image)> {
    let mut out = Vec::new();
    if images.is_empty() {
        return out;
    }
    let mut at = 0;
    while let Some(i) = text[at..].find(IMAGE_TOKEN) {
        let a = at + i;
        at = a + IMAGE_TOKEN.len();
        if let Some((im, n)) = Image::parse(&text[a..]).filter(|(im, _)| images.contains(im)) {
            out.push((a, a + n, im));
            at = a + n;
        }
    }
    out
}

fn base64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut v, mut bits) = (0u32, 0);
    for c in s.bytes() {
        let d = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return None,
        };
        v = v << 6 | d as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((v >> bits) as u8);
            v &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// The bytes a content part carries, when it is an image given inline (nothing is ever fetched).
fn inline(p: &Value) -> Result<Vec<u8>, &'static str> {
    let src = p.get("image_url").map(|u| u.get("url").unwrap_or(u)).or_else(|| p.get("image")).or_else(|| p.get("source").and_then(|s| s.get("data")));
    let s = src.and_then(Value::as_str).ok_or("it carries no picture data")?;
    let b = match s.strip_prefix("data:") {
        Some(d) => d.split_once(";base64,").ok_or("its data is not base64")?.1,
        None if s.contains("://") => return Err("it is a link, and this server does not fetch links"),
        None => s,
    };
    let v = base64(b).filter(|v| !v.is_empty()).ok_or("its data is not base64")?;
    if v.len() > MAX_IMAGE { Err("the file is too large") } else { Ok(v) }
}

fn hash(b: &[u8]) -> u64 {
    let mut h = 0x9E3779B97F4A7C15u64 ^ b.len() as u64;
    for c in b.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0xBF58476D1CE4E5B9);
        h ^= h >> 29;
    }
    h = h.wrapping_mul(0x94D049BB133111EB);
    h ^ h >> 31
}

struct Encoder {
    child: Child,
    to: ChildStdin,
    from: ChildStdout,
    last: Instant,
}

impl Encoder {
    async fn reply(&mut self) -> Result<Value, String> {
        let n = self.from.read_u32_le().await.map_err(|e| format!("the encoder ended ({e})"))? as usize;
        if n > 1 << 16 {
            return Err("a bad answer from the encoder".into());
        }
        let mut b = vec![0; n];
        self.from.read_exact(&mut b).await.map_err(|e| e.to_string())?;
        serde_json::from_slice(&b).map_err(|e| e.to_string())
    }
    async fn start(cmd: &str) -> Result<Encoder, String> {
        let mut child = Command::new("sh").arg("-c").arg(cmd).stdin(Stdio::piped()).stdout(Stdio::piped()).kill_on_drop(true).spawn().map_err(|e| e.to_string())?;
        let (to, from) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
        let mut e = Encoder { child, to, from, last: Instant::now() };
        e.reply().await?;
        Ok(e)
    }
    /// Ok(Err): the encoder refused the image and goes on.
    async fn encode(&mut self, b: &[u8]) -> Result<Result<(u32, u32, Vec<u8>), String>, String> {
        self.to.write_u32_le(b.len() as u32).await.map_err(|e| e.to_string())?;
        self.to.write_all(b).await.map_err(|e| e.to_string())?;
        self.to.flush().await.map_err(|e| e.to_string())?;
        let r = self.reply().await?;
        if r["ok"] != json!(true) {
            return Ok(Err(r["error"].as_str().unwrap_or("refused").chars().take(200).collect()));
        }
        let (h, w) = (r["h"].as_u64().unwrap_or(0) as u32, r["w"].as_u64().unwrap_or(0) as u32);
        let n = h.checked_mul(w).filter(|n| (MIN_ROWS..=MAX_ROWS).contains(n)).ok_or("a bad grid from the encoder")?;
        let mut rows = vec![0; n as usize * ROW_BYTES];
        self.from.read_exact(&mut rows).await.map_err(|e| e.to_string())?;
        self.last = Instant::now();
        Ok(Ok((h, w, rows)))
    }
}

pub struct Vision {
    dir: PathBuf,
    cmd: String,
    max_bytes: u64,
    enc: tokio::sync::Mutex<Option<Encoder>>,
    /// the images of requests in flight, and how many requests hold each
    held: Mutex<HashMap<u64, usize>>,
}

/// A request's images: their files stay until this is dropped.
pub struct Held {
    v: Arc<Vision>,
    hashes: Vec<u64>,
}

impl Held {
    fn add(&mut self, hash: u64) {
        *self.v.held.lock().unwrap().entry(hash).or_insert(0) += 1;
        self.hashes.push(hash);
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let mut held = self.v.held.lock().unwrap();
        for h in &self.hashes {
            if let Some(n) = held.get_mut(h) {
                *n -= 1;
                if *n == 0 {
                    held.remove(h);
                }
            }
        }
    }
}

impl Vision {
    /// `cmd` (a shell command) runs the encoder; it ends after `idle` without an image. `dir` keeps up to `max_bytes` of encoded
    /// images, the least recently used dropped.
    pub fn new(dir: PathBuf, cmd: String, idle: Duration, max_bytes: u64) -> Result<Arc<Vision>, String> {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let v = Arc::new(Vision { dir, cmd, max_bytes, enc: tokio::sync::Mutex::new(None), held: Mutex::new(HashMap::new()) });
        for e in std::fs::read_dir(&v.dir).map_err(|e| e.to_string())?.flatten() {
            if e.path().extension().is_some_and(|x| x == "new") {
                let _ = std::fs::remove_file(e.path()); // half written when the server stopped
            }
        }
        let _ = v.make_room(0); // the limit may be lower than last time
        let w = Arc::downgrade(&v);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep((idle / 4).max(Duration::from_millis(100))).await;
                let Some(v) = w.upgrade() else { return };
                let mut g = v.enc.lock().await;
                if g.as_ref().is_some_and(|e| e.last.elapsed() > idle) {
                    let Encoder { mut child, to, from, .. } = g.take().unwrap();
                    drop((to, from)); // the end of its input ends it
                    let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
                    eprintln!("vision: the encoder was idle and has ended");
                }
            }
        });
        Ok(v)
    }

    fn path(&self, hash: u64) -> PathBuf {
        self.dir.join(format!("{hash:016x}.img"))
    }

    /// An encoded image kept from before; its file counts as used now.
    fn kept(&self, hash: u64) -> Option<Image> {
        use std::io::Read;
        let mut f = std::fs::OpenOptions::new().read(true).write(true).open(self.path(hash)).ok()?;
        let mut b = [0u8; 8];
        f.read_exact(&mut b).ok()?;
        let im = Image { hash, h: u32::from_le_bytes(b[..4].try_into().unwrap()), w: u32::from_le_bytes(b[4..].try_into().unwrap()) };
        let n = im.h.checked_mul(im.w).filter(|n| (MIN_ROWS..=MAX_ROWS).contains(n))?;
        if f.metadata().ok()?.len() != 8 + n as u64 * ROW_BYTES as u64 {
            return None;
        }
        let _ = f.set_modified(SystemTime::now());
        Some(im)
    }

    /// Drops the least recently used images until `room` more bytes fit into the limit; never one of a request in flight.
    fn make_room(&self, room: u64) -> std::io::Result<()> {
        let held = self.held.lock().unwrap();
        let mut all: Vec<_> = std::fs::read_dir(&self.dir)?
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "img"))
            .filter_map(|e| e.metadata().ok().and_then(|m| Some((m.modified().ok()?, m.len(), e.path()))))
            .collect();
        all.sort();
        let mut total: u64 = all.iter().map(|x| x.1).sum();
        for (_, n, p) in all {
            if total + room <= self.max_bytes {
                break;
            }
            let hash = p.file_stem().and_then(|s| s.to_str()).and_then(|s| u64::from_str_radix(s, 16).ok());
            if !hash.is_some_and(|h| held.contains_key(&h)) && std::fs::remove_file(p).is_ok() {
                total -= n;
            }
        }
        if total + room > self.max_bytes {
            return Err(std::io::Error::other("no room for it in the server's picture storage"));
        }
        Ok(())
    }

    fn keep(&self, im: Image, rows: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        self.make_room(8 + rows.len() as u64)?;
        let tmp = self.dir.join(format!("{:016x}.new", im.hash));
        let _ = std::fs::remove_file(&tmp);
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
        let r = f.write_all(&im.h.to_le_bytes()).and_then(|_| f.write_all(&im.w.to_le_bytes())).and_then(|_| f.write_all(rows));
        drop(f);
        r.and_then(|_| std::fs::rename(&tmp, self.path(im.hash))).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
    }

    async fn image(&self, b: &[u8], held: &mut Held) -> Result<Image, String> {
        let hash = hash(b);
        let mut g = self.enc.lock().await; // the encoder does one at a time, and the same image twice only once
        if let Some(im) = self.kept(hash) {
            held.add(hash);
            return Ok(im);
        }
        let t = Instant::now();
        let mut err = String::new();
        for _ in 0..2 {
            let work = async {
                if g.is_none() {
                    *g = Some(Encoder::start(&self.cmd).await?);
                }
                g.as_mut().unwrap().encode(b).await
            };
            match tokio::time::timeout(TIMEOUT, work).await.unwrap_or_else(|_| Err("the encoder did not answer in time".into())) {
                Ok(Ok((h, w, rows))) => {
                    let im = Image { hash, h, w };
                    self.keep(im, &rows).map_err(|e| e.to_string())?;
                    held.add(hash);
                    eprintln!("vision: an image of {} KB: {h} x {w} = {} tokens in {:.2} s", b.len() >> 10, im.rows(), t.elapsed().as_secs_f64());
                    return Ok(im);
                }
                Ok(Err(e)) => return Err(e),
                Err(e) => {
                    err = e;
                    *g = None; // ended or out of step: a new one
                }
            }
        }
        Err(err)
    }

    /// The image parts of a request's messages become text parts with their markers; one that cannot be used becomes a note.
    pub async fn resolve(self: &Arc<Self>, req: &mut Value) -> (Vec<Image>, Held) {
        let mut out: Vec<Image> = Vec::new();
        let mut held = Held { v: self.clone(), hashes: Vec::new() };
        for m in req.get_mut("messages").and_then(Value::as_array_mut).into_iter().flatten() {
            for p in m.get_mut("content").and_then(Value::as_array_mut).into_iter().flatten() {
                if !matches!(p.get("type").and_then(Value::as_str), Some("image" | "image_url")) {
                    continue;
                }
                let r = match inline(p) {
                    Ok(b) => self.image(&b, &mut held).await,
                    Err(e) => Err(e.to_string()),
                };
                let text = match r {
                    Ok(im) => {
                        if !out.contains(&im) {
                            out.push(im);
                        }
                        format!("<|begin_of_image|>{}<|end_of_image|>", im.marker())
                    }
                    Err(e) => {
                        eprintln!("vision: an image left out: {e}");
                        format!("[An image was here, but it could not be opened: {}. Do not guess what it shows.]", e.replace("<|", "< |"))
                    }
                };
                *p = json!({"type": "text", "text": text});
            }
        }
        (out, held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers_and_base64() {
        let im = Image { hash: 0xabc, h: 4, w: 5 };
        let m = im.marker();
        assert_eq!(m, "<|image|>0000000000000abc:4x5;");
        assert_eq!(Image::parse(&format!("{m}x")), Some((im, m.len())));
        for bad in ["<|image|>", "<|image|>0000000000000abc:4x5", "<|image|>abc:4x5;", "<|image|>0000000000000abc:1x5;", "<|image|>ééééééééééééééééééééééééééééééééé;", "<|image|>0000000000000abc:99999x99999;"] {
            assert_eq!(Image::parse(bad), None, "{bad}");
        }
        let t = format!("a<|image|>b{m}{m} <|image|>0000000000000abd:4x5;");
        assert_eq!(markers(&t, &[im]).iter().map(|x| (x.0, x.1)).collect::<Vec<_>>(), [(11, 11 + m.len()), (11 + m.len(), 11 + 2 * m.len())]);
        assert!(markers(&t, &[]).is_empty());
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVs\nbG8h").unwrap(), b"hello!");
        assert!(base64("a*b").is_none());
        assert!(inline(&json!({"type": "image_url", "image_url": {"url": "https://x/y.png"}})).is_err());
        assert_eq!(inline(&json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}})).unwrap(), b"hello");
    }

    #[tokio::test]
    async fn encodes_once_and_survives_a_dead_encoder() {
        let dir = std::env::temp_dir().join(format!("glm54-vision-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let py = dir.join("enc.py");
        // refuses "bad", dies at "die" once, else 4 x 5 rows of the input's length
        std::fs::write(&py, r#"
import sys, struct, json, os
i, o = sys.stdin.buffer, sys.stdout.buffer
def put(j, b=b''):
    s = json.dumps(j).encode(); o.write(struct.pack('<I', len(s)) + s + b); o.flush()
put({'ok': True, 'ready': True})
while True:
    n = i.read(4)
    if len(n) < 4: break
    b = i.read(struct.unpack('<I', n)[0])
    open(sys.argv[1] + '/log', 'ab').write(b + b' ')
    if b == b'bad': put({'ok': False, 'error': 'no <|image|>'}); continue
    if b == b'die' and not os.path.exists(sys.argv[1] + '/died'): open(sys.argv[1] + '/died', 'w'); sys.exit(1)
    put({'ok': True, 'h': 4, 'w': 5}, bytes([len(b)]) * (20 * 12288))
"#).unwrap();
        let v = Vision::new(dir.join("img"), format!("exec python3 -I {} {}", py.display(), dir.display()), Duration::from_millis(400), 1 << 30).unwrap();
        let part = |b: &str| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b}")}});
        let mut req = json!({"messages": [{"role": "user", "content": "x"}, {"role": "tool", "content": [part("Z29vZA=="), {"type": "text", "text": "t"}, part("YmFk"), part("Z29vZA=="), part("ZGll")]}]});
        let (ims, _held) = v.resolve(&mut req).await;
        assert_eq!(ims.len(), 2);
        let c = &req["messages"][1]["content"];
        assert_eq!(c[0]["text"], json!(format!("<|begin_of_image|>{}<|end_of_image|>", ims[0].marker())));
        assert_eq!(c[0], c[3]);
        assert!(c[2]["text"].as_str().unwrap().contains("could not be opened: no < |image|>"));
        assert_eq!(std::fs::read(dir.join("log")).unwrap(), b"good bad die die ");
        let f = std::fs::read(v.path(ims[0].hash)).unwrap();
        assert_eq!((f.len(), f[0], f[4], f[8]), (8 + 20 * 12288, 4, 5, 4));
        tokio::time::sleep(Duration::from_millis(900)).await;
        assert!(v.enc.lock().await.is_none()); // idle: ended
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn the_limit_holds_and_requests_keep_their_images() {
        let dir = std::env::temp_dir().join(format!("glm54-vision-limit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("0000000000000009.new"), b"half").unwrap();
        let rows = vec![0u8; 20 * ROW_BYTES];
        let one = 8 + rows.len() as u64;
        let new = |n: u64| Vision::new(dir.clone(), "false".into(), Duration::from_secs(60), n * one).unwrap();
        let im = |hash| Image { hash, h: 4, w: 5 };
        let there = |v: &Vision| (1..=9).filter(|&h| v.path(h).exists()).collect::<Vec<u64>>();
        let v = new(2);
        assert!(!dir.join("0000000000000009.new").exists());
        let pause = || std::thread::sleep(Duration::from_millis(20));
        for h in 1..=3 {
            v.keep(im(h), &rows).unwrap();
            pause();
        }
        assert_eq!(there(&v), [2, 3]);
        let mut held = Held { v: v.clone(), hashes: Vec::new() };
        held.add(2);
        v.keep(im(4), &rows).unwrap(); // 2 is older than 3 but in use
        assert_eq!(there(&v), [2, 4]);
        held.add(4);
        assert!(v.keep(im(5), &rows).is_err()); // everything in use: refused, the limit holds
        assert_eq!(there(&v), [2, 4]);
        drop(held);
        assert!(v.held.lock().unwrap().is_empty());
        v.keep(im(5), &rows).unwrap();
        assert_eq!(there(&v), [4, 5]);
        pause();
        assert_eq!(there(&new(1)), [5]); // a lower limit at the next start
        let _ = std::fs::remove_dir_all(&dir);
    }
}
