const NS = "http://www.w3.org/2000/svg";
const text = (s) => String(s).replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

const TREE = {
  fir: '<path d="M0 -24l6 22h-12z" class="leaf"/><path d="M0 -24l6 22h-5z" class="dark"/><path d="M0 -2v5" class="stem"/>',
  round: '<path d="M0 -6v9" class="stem"/><circle cy="-12" r="7" class="leaf"/><path d="M0 -19a7 7 0 0 1 0 14a11 11 0 0 0 0 -14z" class="dark"/>',
};
const BOAT = '<title></title><rect x="-13" y="-20" width="26" height="28" class="reach"/><path d="M-8 0h16l-3.500 5h-9z" class="hull"/><path d="M0 -1.500v-14l8 12z" class="sail"/><path d="M-1.500 -1.500v-11l-6 9.500z" class="sail"/>';

// contour lines of a few hills, the same on every visit
function hills() {
  return [[500, 66, 62], [300, 392, 92], [735, 236, 48], [820, 26, 40]].map(([cx, cy, size]) => [6, 5, 4, 3, 2, 1].map((k) => {
    const points = Array.from({ length: 40 }, (_, i) => {
      const a = (i / 40) * 2 * Math.PI, r = (size * k) / 6;
      return `${(cx + r * 1.75 * Math.cos(a) * (1 + 0.09 * Math.sin(3 * a + cx))).toFixed(1)},${(cy + r * 0.62 * Math.sin(a) * (1 + 0.12 * Math.cos(2 * a + cy)) - (6 - k) * 4).toFixed(1)}`;
    });
    return `<polygon points="${points.join(" ")}" class="${k > 1 ? "ring" : "top"}"/>`;
  }).join("")).join("");
}

// one element per id, so an element that stays can move to its new place
function sync(layer, items, make, place) {
  const old = new Map([...layer.children].map((el) => [el.dataset.id, el]));
  for (const item of items) {
    let el = old.get(String(item.id));
    if (!el) {
      el = document.createElementNS(NS, "g");
      el.dataset.id = item.id;
      el.innerHTML = make(item);
      layer.append(el);
    }
    old.delete(String(item.id));
    place(el, item);
  }
  old.forEach((el) => el.remove());
}

export default function ({ parentElement, data }) {
  const root = parentElement.querySelector(".river");
  const layer = (name) => root.querySelector(`.${name}`);
  const svg = root.querySelector("svg");
  svg.setAttribute("aria-label", data.alt);
  if (!layer("hills").firstChild) {
    layer("hills").innerHTML = hills();
    for (const name of ["bank", "water", "flow"]) layer(name).innerHTML = "<path/>".repeat(3);
  }
  for (const name of ["bank", "water", "flow"]) {
    [...layer(name).children].forEach((path, i) => path.setAttribute("d", data.arms[i][name]));
  }
  sync(layer("trees"), data.trees, (t) => TREE[t.fir ? "fir" : "round"], (el, t) => {
    el.setAttribute("transform", `translate(${t.x} ${t.y}) scale(${t.size})`);
    el.classList.toggle("wet", !t.dry);
  });
  sync(layer("boats"), data.boats, () => BOAT, (el, b) => {
    el.style.transform = `translate(${b.x}px, ${b.y}px)`;
    el.classList.toggle("done", b.done);
    el.firstChild.textContent = b.name;
  });
  root.querySelector(".tags").innerHTML = data.tags.map((t) =>
    `<div style="left:${t.x / 12}%;top:${t.y / 4.2}%"><b>${text(t.big)}</b>${text(t.small)}</div>`).join("");
}
