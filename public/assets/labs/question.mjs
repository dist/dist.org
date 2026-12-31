// Portable CPU inference. All learned weights stay packed, low bit first.
// Each input quartet needs only 16 signed sums, reused by every output row.
function createNetwork(spec) {
  const {dim:d, heads, depth, window:limit, vocab} = spec;
  const width = d / heads, size = Object.keys(vocab).length;
  const packed = Uint8Array.from(atob(spec.weights), c => c.charCodeAt(0));
  let offset = 0;
  const lookup = new Float32Array(8*d);
  function matrix(n, m) {
    const start = offset;
    offset += n*m/8;
    const scale = 1/Math.sqrt(n);
    return (x, dest, first=0) => {
      for (let i=0; i<n; i+=4) {
        const a=x[i], b=x[i+1], c=x[i+2], e=x[i+3];
        const p = i*4;
        lookup[p] = -a-b-c-e;
        lookup[p+1] = a-b-c-e;
        lookup[p+2] = -a+b-c-e;
        lookup[p+3] = a+b-c-e;
        for (let j=0; j<4; j++) lookup[p+j+4] = lookup[p+j]+2*c;
        for (let j=0; j<8; j++) lookup[p+15-j] = -lookup[p+j];
      }
      let k = start+first*n/8;
      for (let j=0; j<dest.length; j++) {
        let sum = 0;
        for (let p=0; p<n*4; p+=32) {
          const byte = packed[k++];
          sum += lookup[p+(byte&15)] + lookup[p+16+(byte>>4)];
        }
        dest[j] = sum*scale;
      }
    };
  }
  const pos = Array.from({length:limit},(_,t) => Float32Array.from({length:d},(_,j) => {
    const angle = t * 10000**(-(j&~1)/d);
    return 0.35*(j%2 ? Math.cos(angle) : Math.sin(angle));
  }));
  function embedding(id,t) {
    const x = new Float32Array(d);
    for(let i=0;i<d;i++) {
      const bit = (packed[(id*d+i)>>3] >> (i&7))&1;
      x[i] = 2*bit-1+pos[t][i];
    }
    return x;
  }
  offset += size*d/8;
  const layers = Array.from({length:depth}, () => ({
    qkv:matrix(d,3*d), out:matrix(d,d), up:matrix(d,2*d), down:matrix(2*d,d)
  }));
  const head = matrix(d,size);
  if (offset !== packed.length || d%8 || d%heads) throw Error("Incompatible binary router");
  const normal = new Float32Array(d), delta = new Float32Array(d);
  const up = new Float32Array(d*2), att = new Float32Array(d), scores = new Float32Array(limit);
  const qkv = Array.from({length:limit}, () => new Float32Array(3*d));
  function norm(x) {
    let ss=0;
    for(let j=0;j<d;j++) ss+=x[j]*x[j];
    const s=1/Math.sqrt(ss/d+1e-5);
    for(let j=0;j<d;j++) normal[j]=x[j]*s;
    return normal;
  }
  function softmax(a, n) {
    let max=-Infinity, total=0;
    for(let i=0;i<n;i++) max=Math.max(max,a[i]);
    for(let i=0;i<n;i++) total+=(a[i]=Math.exp(a[i]-max));
    for(let i=0;i<n;i++) a[i]/=total;
  }
  return function next(ids, first=0, count=size) {
    if (!ids.length || ids.length>limit) throw Error("Invalid token count");
    const xs = ids.map(embedding);
    const last = xs.length-1;
    for(const layer of layers) {
      for(let t=0;t<=last;t++) layer.qkv(norm(xs[t]),qkv[t]);
      for(let t=layer===layers.at(-1)?last:0; t<=last; t++) {
        const x = xs[t];
        att.fill(0);
        for(let h=0;h<d;h+=width) {
          for(let s=0;s<=t;s++) {
            let dot=0;
            for(let j=h;j<h+width;j++) dot += qkv[t][j]*qkv[s][d+j];
            scores[s]=dot/Math.sqrt(width);
          }
          softmax(scores,t+1);
          for(let s=0;s<=t;s++) {
            for(let j=h;j<h+width;j++) att[j]+=scores[s]*qkv[s][d*2+j];
          }
        }
        layer.out(att,delta);
        for(let j=0;j<d;j++) x[j]+=delta[j];
        layer.up(norm(x),up);
        for(let j=0;j<2*d;j++) up[j]=Math.max(0,up[j]);
        layer.down(up,delta);
        for(let j=0;j<d;j++) x[j]+=delta[j];
      }
    }
    const logits=new Float32Array(count);
    head(norm(xs[last]),logits,first);
    const probs=logits.slice();
    softmax(probs,probs.length);
    return {logits,probs};
  };
}


function draft(net, spec, topic, seed=Date.now()) {
  const index=spec.topics.indexOf(topic);
  if(index<0) throw new RangeError("Expected one of "+spec.topics.join(", "));
  const seq=[2,index+3], tokens=Object.keys(spec.vocab);
  let state=(Number(seed)|0) || 17;
  while(seq.length<spec.window) {
    const {logits}=net(seq);
    const top=Array.from(logits.keys()).filter(i=>i===1||i>=spec.topics.length+3)
      .sort((a,b)=>logits[b]-logits[a]).slice(0,6);
    const weights=top.map(i=>Math.exp((logits[i]-logits[top[0]])/.72));
    state=(Math.imul(1664525,state)+1013904223)>>>0;
    let r=(state/4294967296)*weights.reduce((a,b)=>a+b,0), i=0;
    while(i+1<top.length && (r-=weights[i])>0) i++;
    if(top[i]===1) break;
    seq.push(top[i]);
  }
  const line=seq.slice(2).map(i=>tokens[i]).join(" ");
  return line.charAt(0).toUpperCase()+line.slice(1)+"?";
}

const spec={"vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"<food>":3,"<water>":4,"<energy>":5,"<materials>":6,"a":7,"access":8,"affect":9,"amount":10,"automated":11,"bill":12,"budget":13,"capacity":14,"choice":15,"collection":16,"cooling":17,"cost":18,"costs":19,"crops":20,"cycle":21,"daily":22,"daylight":23,"demand":24,"desk":25,"does":26,"dry":27,"during":28,"electricity":29,"energy":30,"exchange":31,"first":32,"five":33,"floors":34,"food":35,"for":36,"fresh":37,"glasshouse":38,"greens":39,"growing":40,"harvest":41,"harvesting":42,"heat":43,"heating":44,"how":45,"in":46,"indoor":47,"insulation":48,"items":49,"layout":50,"library":51,"lighting":52,"local":53,"material":54,"month":55,"needs":56,"new":57,"number":58,"of":59,"on":60,"one":61,"our":62,"over":63,"parts":64,"plan":65,"planting":66,"power":67,"produce":68,"quantity":69,"rainfall":70,"rainwater":71,"recovery":72,"repair":73,"repairs":74,"return":75,"returns":76,"reuse":77,"reused":78,"roof":79,"saved":80,"schedule":81,"scrap":82,"season":83,"shading":84,"shorter":85,"sorting":86,"storage":87,"summer":88,"supply":89,"system":90,"the":91,"to":92,"tool":93,"town":94,"use":95,"vegetables":96,"waste":97,"water":98,"watering":99,"weekends":100,"weekly":101,"window":102,"winter":103,"workshop":104,"year":105,"years":106},"topics":["food","water","energy","materials"],"dim":64,"heads":4,"depth":2,"window":24,"weights":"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"};
const net=createNetwork(spec);
export function question(...args) {return draft(net,spec,...args)}
