// Animate only the low-frequency light. The residual texture never changes position.
function startWisps(ctx) {
  const width = 400, left = 760;
  const clamp = x => Math.max(0, Math.min(1, x));
  const smooth = x => clamp(x) ** 2 * (3 - 2 * clamp(x));
  function layer(top, height, phase) {
    const src = ctx.getImageData(left, top, width, height).data;
    const frame = ctx.createImageData(width, height);
    const base = new Float32Array(src.length);
    const light = new Float32Array(src.length);
    // Two separable box passes suppress film grain before extracting the light.
    let blur = Float32Array.from(src);
    for (const step of [4, width*4, 4, width*4]) {
      const next = new Float32Array(src.length);
      for (let i=0; i<src.length; i++) {
        const pos = step === 4 ? (i>>2)%width : Math.floor(i/step);
        const end = (step === 4 ? width : height)-1;
        for (let k=-3; k<=3; k++)
          next[i] += blur[i + Math.max(-pos, Math.min(end-pos,k))*step]/7;
      }
      blur = next;
    }
    for (let y=0; y<height; y++) {
      const row = y*width*4;
      for (let x=0; x<width; x++) {
        const p = row+x*4;
        const mask = smooth((155-Math.abs(x-200))/55);
        const donor = row+4*(12+(x%72));
        for (let c=0; c<3; c++) {
          const a = blur[row+4*42+c], b = blur[row+4*358+c];
          const neutral = a+(b-a)*clamp((x-42)/316);
          light[p+c] = mask*(blur[p+c]-neutral);
          // Restore stationary grain under the opaque core as it moves away.
          const core = smooth((blur[p]-95)/110)*mask;
          base[p+c] = src[p+c]-light[p+c]+core*(src[donor+c]-blur[donor+c])*.65;
        }
        frame.data[p+3] = 255;
      }
    }
    return t => {
      for (let y=0; y<height; y++) {
        const d = top ? y/(height-1) : 1-y/(height-1);
        const e = smooth(d);
        const wave = (n,k) => Math.sin(n*t-k*d+phase);
        const drift = e*(23*wave(13,3)+10*wave(31,6)+5*wave(47,10)+8*wave(5,2));
        const stretch = 1+e*(.065*wave(23,5)+.035*wave(53,9));
        const gain = 1+e*(.028*wave(43,7)+.018*wave(71,12));
        const row = y*width*4;
        for (let x=0; x<width; x++) {
          const u = Math.max(0, Math.min(width-2,200+(x-200-drift)*stretch));
          const j = row+4*Math.floor(u), f = u%1;
          const p = row+4*x;
          for (let c=0; c<3; c++)
            frame.data[p+c] = base[p+c]+gain*(light[j+c]*(1-f)+light[j+4+c]*f);
        }
      }
      ctx.putImageData(frame,left,top);
    };
  }
  const upper = layer(0,148,0), lower = layer(920,160,2.3);
  let last = -Infinity;
  // 15 fps is plenty for a 90 s drift loop and halves the per-pixel work.
  function tick(ms) {
    if (ms-last >= 1000/15-.5) {
      const t = 2*Math.PI*(Date.now()%90000)/90000;
      upper(t);
      lower(t);
      last = ms;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
