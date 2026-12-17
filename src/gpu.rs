//! Experimental full-state challenge. No residency theorem is asserted.
use super::{drsample, hash, hex, Hash};
use std::{
    env, fs,
    io::{self, BufRead},
};
pub fn parse(s: &str) -> Result<Hash, String> {
    if s.len() != 64 || !s.is_ascii() {
        return Err("expected 64 ASCII hex characters".into());
    }
    let mut h = [0; 32];
    for i in 0..32 {
        h[i] = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).map_err(|e| e.to_string())?
    }
    Ok(h)
}
#[cfg(test)]
pub fn response(data: &[u8], commit: &Hash, nonce: &Hash) -> Result<Hash, String> {
    if data.is_empty() || data.len() % 32 != 0 {
        return Err("invalid state size".into());
    }
    let mut out = [0; 32];
    for (i, label) in data.chunks_exact(32).enumerate() {
        let mut b = vec![50];
        b.extend(commit);
        b.extend(nonce);
        b.extend((i as u64).to_le_bytes());
        b.extend(label);
        let h = hash(&b);
        for j in 0..32 {
            out[j] ^= h[j]
        }
    }
    Ok(out)
}
pub fn cli() -> Option<Result<(), String>> {
    let a: Vec<_> = env::args().collect();
    if !a.get(1).map_or(false, |v| v.starts_with("gpu-")) {
        return None;
    }
    Some(run(&a))
}
fn run(a: &[String]) -> Result<(), String> {
    match a[1].as_str() {
        "gpu-setup" => {
            if a.len() != 5 {
                return Err("gpu-setup NODES SEED_HEX FILE".into());
            }
            let n = a[2].parse::<usize>().map_err(|e| e.to_string())?;
            let seed = parse(&a[3])?;
            let labels = drsample::state(&seed, n)?;
            let mut f=std::io::BufWriter::with_capacity(1024*1024,fs::OpenOptions::new().write(true).create_new(true).open(&a[4]).map_err(|e|e.to_string())?);
            use std::io::Write;
            let mut h=crate::stream_hash::Sha::new();
            for (i,label) in labels.iter().enumerate() {f.write_all(label).map_err(|e|e.to_string())?;h.update(label);if (i+1)%(16*1024*1024)==0 {eprintln!("written_hashed_bytes={} target_bytes={}",(i+1)*32,labels.len()*32);}}
            f.flush().map_err(|e|e.to_string())?;
            println!("state_bytes={} commitment={}",labels.len()*32,hex(&h.finish()));
            Ok(())
        }
        "gpu-cpu-worker" => {
            if a.len() != 3 && a.len()!=4 {
                return Err("gpu-cpu-worker FILE".into());
            }
            use std::io::{Read,Seek};
            let size=if a.len()==4{a[3].parse::<u64>().map_err(|e|e.to_string())?}else{fs::metadata(&a[2]).map_err(|e|e.to_string())?.len()};
            if size==0 || size%32!=0 || fs::metadata(&a[2]).map_err(|e|e.to_string())?.len()<size{return Err("invalid prefix length".into())}
            let mut file=fs::File::open(&a[2]).map_err(|e|e.to_string())?;
            let commit=crate::stream_hash::reader((&mut file).take(size)).map_err(|e|e.to_string())?;
            println!("READY {} {}", size, hex(&commit));
            for line in io::stdin().lock().lines() {
                let l = line.map_err(|e| e.to_string())?;
                let words: Vec<_> = l.split_whitespace().collect();
                if words.len() != 2 {
                    return Err("expected ROUND NONCE".into());
                }
                let nonce = parse(words[1])?;
                println!("{} {}", words[0], {file.rewind().map_err(|e|e.to_string())?;let mut answer=[0u8;32];let mut b=vec![0;1024*1024];let mut offset=0u64;while offset<size{let n=(size-offset).min(b.len() as u64) as usize;file.read_exact(&mut b[..n]).map_err(|e|e.to_string())?;for (i,label) in b[..n].chunks_exact(32).enumerate(){let digest=crate::tagged(50,&[&commit,&nonce,&(offset/32+i as u64).to_le_bytes(),label]);for j in 0..32{answer[j]^=digest[j]}}offset+=n as u64;}hex(&answer)});
            }
            Ok(())
        }
        _ => Err("unknown gpu command".into()),
    }
}
#[test]
fn challenge_binding() {
    let d = vec![7; 96];
    let c = hash(&d);
    let n = [4; 32];
    let h = response(&d, &c, &n).unwrap();
    assert_ne!(h, response(&d, &c, &[5; 32]).unwrap());
    for i in 0..d.len() {
        let mut changed = d.clone();
        changed[i] ^= 1;
        assert_ne!(h, response(&changed, &c, &n).unwrap());
    }
    assert!(parse(&"é".repeat(32)).is_err());
}
