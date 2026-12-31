'use strict';
window.DISTBit=Object.freeze({route:(()=>{// Portable CPU inference. All learned weights stay packed, low bit first.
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
function route(...args) {return classify(net,spec,...args)}

return route;})(),
material:(()=>{// Portable CPU inference. All learned weights stay packed, low bit first.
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
function material(...args) {return classify(net,spec,...args)}

return material;})(),
question:(()=>{// Portable CPU inference. All learned weights stay packed, low bit first.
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
function question(...args) {return draft(net,spec,...args)}

return question;})()});
