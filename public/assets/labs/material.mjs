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


function classify(net, spec, text) {
  if (typeof text !== "string") throw new TypeError("Expected a short English description");
  const ids = (text.toLowerCase().match(/[a-z0-9]+/g) || [])
    .slice(2-spec.window).map(w => Object.hasOwn(spec.vocab,w) ? spec.vocab[w] : 1);
  const {probs} = net([2,...ids,3],4,spec.labels.length);
  const score = Math.max(...probs);
  const review = score < .70 || !ids.some(id=>id!==1);
  return {label:review ? "review" : spec.labels[probs.indexOf(score)], score, review};
}

const spec={"vocab":{"<pad>":0,"<unk>":1,"<bos>":2,"<route>":3,"<paper>":4,"<metal>":5,"<glass>":6,"<wood>":7,"<textile>":8,"<plastic>":9,"a":10,"about":11,"acrylic":12,"aluminium":13,"aluminum":14,"bags":15,"bamboo":16,"bars":17,"birch":18,"blankets":19,"blocks":20,"boards":21,"bolts":22,"bottle":23,"bottles":24,"boxes":25,"brass":26,"bronze":27,"brought":28,"brown":29,"buckets":30,"can":31,"cans":32,"canvas":33,"caps":34,"cardboard":35,"carton":36,"cartons":37,"cedar":38,"clear":39,"cloth":40,"clothes":41,"clothing":42,"colored":43,"containers":44,"copper":45,"corrugated":46,"cotton":47,"could":48,"crates":49,"cups":50,"curtains":51,"denim":52,"do":53,"drinking":54,"envelopes":55,"fabric":56,"film":57,"foil":58,"for":59,"get":60,"glass":61,"glasses":62,"glassware":63,"green":64,"hardwood":65,"have":66,"hdpe":67,"help":68,"i":69,"iron":70,"is":71,"jars":72,"jeans":73,"ldpe":74,"linen":75,"local":76,"lot":77,"lumber":78,"magazine":79,"magazines":80,"maple":81,"metal":82,"need":83,"needs":84,"newspaper":85,"newspapers":86,"newsprint":87,"notebooks":88,"oak":89,"of":90,"offcuts":91,"office":92,"old":93,"our":94,"packaging":95,"packing":96,"pallets":97,"panels":98,"panes":99,"paper":100,"paperboard":101,"pet":102,"pine":103,"pipes":104,"planks":105,"plastic":106,"please":107,"plywood":108,"polyethylene":109,"polypropylene":110,"polystyrene":111,"pvc":112,"requests":113,"school":114,"scrap":115,"scraps":116,"sheets":117,"shirts":118,"silk":119,"softwood":120,"some":121,"someone":122,"steel":123,"take":124,"team":125,"textile":126,"textiles":127,"the":128,"there":129,"timber":130,"tin":131,"today":132,"towels":133,"town":134,"trays":135,"tumblers":136,"vases":137,"want":138,"we":139,"what":140,"who":141,"window":142,"windows":143,"wire":144,"with":145,"wood":146,"wooden":147,"wool":148,"you":149,"zinc":150},"labels":["paper","metal","glass","wood","textile","plastic"],"dim":64,"heads":4,"depth":2,"window":24,"weights":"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"};
const net=createNetwork(spec);
export function material(...args) {return classify(net,spec,...args)}
