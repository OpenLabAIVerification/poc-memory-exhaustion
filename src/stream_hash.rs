use crate::{Hash,K};
pub struct Sha { h:[u32;8], pending:Vec<u8>, len:u64 }
impl Sha {
 pub fn new()->Self{Self{h:[0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19],pending:Vec::new(),len:0}}
 pub fn update(&mut self,data:&[u8]){self.len+=data.len() as u64;self.pending.extend_from_slice(data);let n=self.pending.len()/64*64;for chunk in self.pending[..n].chunks_exact(64){compress(&mut self.h,chunk)}self.pending.drain(..n);}
 pub fn finish(mut self)->Hash{let bits=self.len*8;self.update(&[128]);while self.pending.len()!=56{self.update(&[0])}self.update(&bits.to_be_bytes());let mut out=[0;32];for(i,v)in self.h.iter().enumerate(){out[i*4..i*4+4].copy_from_slice(&v.to_be_bytes())}out}
}
fn compress(h:&mut [u32;8],chunk:&[u8]){
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap())
        }
        for i in 16..64 {
            let a = w[i - 15];
            let b = w[i - 2];
            w[i] = w[i - 16]
                .wrapping_add(a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3))
                .wrapping_add(w[i - 7])
                .wrapping_add(b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10));
        }
        let [mut a, mut b, mut c, mut e0, mut e, mut f, mut g, mut z] = *h;
        for i in 0..64 {
            let t = z
                .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let u = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            z = g;
            g = f;
            f = e;
            e = e0.wrapping_add(t);
            e0 = c;
            c = b;
            b = a;
            a = t.wrapping_add(u);
        }
        for (v, t) in h.iter_mut().zip([a, b, c, e0, e, f, g, z]) {
            *v = v.wrapping_add(t)
        }
}
pub fn reader(mut r:impl std::io::Read)->std::io::Result<Hash>{let mut h=Sha::new();let mut b=vec![0;1024*1024];loop{let n=r.read(&mut b)?;if n==0{break}h.update(&b[..n])}Ok(h.finish())}
#[test]fn streaming_matches(){for n in [0,1,55,56,63,64,65,128,10000]{let d=vec![7;n];let mut h=Sha::new();for c in d.chunks(13){h.update(c)}assert_eq!(h.finish(),crate::hash(&d));}}
