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

const spec={"vocab":{"<pad>":0,"<unk>":1,"<bos>":2,"<route>":3,"<grow>":4,"<make>":5,"<repair>":6,"<recover>":7,"<research>":8,"3d":9,"a":10,"about":11,"analysis":12,"analyze":13,"apart":14,"assemble":15,"basil":16,"bench":17,"benchmark":18,"bike":19,"bottles":20,"boxes":21,"bracket":22,"brackets":23,"broke":24,"broken":25,"brought":26,"build":27,"can":28,"collect":29,"collection":30,"compare":31,"conduct":32,"construct":33,"could":34,"craft":35,"crates":36,"create":37,"crops":38,"cut":39,"damaged":40,"data":41,"designs":42,"discarded":43,"dismantle":44,"do":45,"document":46,"donate":47,"drop":48,"energy":49,"evaluate":50,"experiment":51,"fabricate":52,"fabrication":53,"fan":54,"farm":55,"faulty":56,"fix":57,"food":58,"for":59,"fresh":60,"fruit":61,"garden":62,"get":63,"greenhouse":64,"greens":65,"grow":66,"growing":67,"harvest":68,"have":69,"help":70,"herbs":71,"hinge":72,"i":73,"indoor":74,"investigate":75,"is":76,"kitchen":77,"leafy":78,"leaking":79,"leftover":80,"lettuce":81,"local":82,"loose":83,"lot":84,"machine":85,"make":86,"manufacture":87,"manufacturing":88,"material":89,"materials":90,"measure":91,"measurements":92,"mend":93,"monitor":94,"more":95,"my":96,"need":97,"needs":98,"new":99,"not":100,"of":101,"off":102,"offcuts":103,"old":104,"our":105,"packaging":106,"panels":107,"part":108,"parts":109,"patch":110,"planting":111,"plants":112,"please":113,"print":114,"produce":115,"production":116,"pump":117,"rack":118,"rebuild":119,"reclaim":120,"record":121,"recover":122,"recovery":123,"recycle":124,"recycling":125,"refurbish":126,"repair":127,"repairs":128,"replace":129,"replacement":130,"repurpose":131,"requests":132,"research":133,"restore":134,"results":135,"return":136,"reusable":137,"reuse":138,"run":139,"salad":140,"salvage":141,"savings":142,"school":143,"scrap":144,"seedlings":145,"service":146,"shelves":147,"shelving":148,"snapped":149,"some":150,"someone":151,"sort":152,"spacer":153,"spare":154,"start":155,"stopped":156,"study":157,"surplus":158,"survey":159,"t":160,"take":161,"team":162,"test":163,"the":164,"there":165,"today":166,"tomatoes":167,"tools":168,"torn":169,"town":170,"track":171,"trial":172,"two":173,"upcycle":174,"use":175,"used":176,"vegetables":177,"want":178,"waste":179,"water":180,"we":181,"what":182,"who":183,"with":184,"won":185,"working":186,"you":187},"labels":["grow","make","repair","recover","research"],"dim":64,"heads":4,"depth":2,"window":24,"weights":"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"};
const net=createNetwork(spec);
export function route(...args) {return classify(net,spec,...args)}
