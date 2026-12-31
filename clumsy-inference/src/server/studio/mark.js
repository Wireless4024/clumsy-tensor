/*
 * Clumsy Inference artwork. The three editable inputs are sRGB colors.
 * Returns portable, self-contained SVG. No fonts, bitmaps or scripts in the export.
 */
const GlassMark = (() => {
  const defaults = { body: '#1279ff', light: '#6ae7ff', rim: '#ffac45' };
  const white = '#ffffff';
  const mix = (a, b, f) =>
    '#' +
    [1, 3, 5]
      .map((i) => {
        const x = parseInt(a.slice(i, i + 2), 16),
          y = parseInt(b.slice(i, i + 2), 16);
        return Math.round(x + (y - x) * f)
          .toString(16)
          .padStart(2, '0');
      })
      .join('');
  function svg(palette = defaults, banner = true, happy = false) {
    const clean = (key) => (/^#[A-Fa-f0-9]{6}$/.test(palette[key]) ? palette[key] : defaults[key]);
    const b = clean('body'),
      c = clean('light'),
      g = clean('rim');
    const ice = mix(c, white, 0.84),
      sun = mix(g, white, 0.68),
      mid = mix(b, c, 0.55);
    const deep = mix(b, '#010216', 0.56),
      ink = mix(b, '#000010', 0.91),
      blue = mix(b, '#03042b', 0.19);
    const def = [];
    const paint = (k) => 'url(#' + k + ')';
    function gradient(id, stops, attr = '', kind = 'linearGradient') {
      def.push(
        '<' +
          kind +
          ' id="' +
          id +
          '" ' +
          attr +
          '>' +
          stops
            .map(
              ([p, v, o = 1]) =>
                '<stop offset="' +
                p +
                '%" stop-color="' +
                v +
                '"' +
                (o === 1 ? '' : ' stop-opacity="' + o + '"') +
                '/>',
            )
            .join('') +
          '</' +
          kind +
          '>',
      );
    }
    const radial = (id, stops) => gradient(id, stops, '', 'radialGradient');
    function fog(id, color, alpha = 1) {
      radial(id, [
        [0, color, alpha],
        [40, color, alpha * 0.29],
        [100, color, 0],
      ]);
    }
    const halo = (id, x, y, rx, ry, a = 1) =>
      '<ellipse cx="' +
      x +
      '" cy="' +
      y +
      '" rx="' +
      rx +
      '" ry="' +
      ry +
      '" opacity="' +
      a +
      '" fill="' +
      paint(id) +
      '"/>';
    const path = (d, fill = 'none', stroke = 'none', w = 1, opacity = 1, more = '') =>
      '<path d="' +
      d +
      '" fill="' +
      fill +
      '" stroke="' +
      stroke +
      '" stroke-width="' +
      w +
      '" opacity="' +
      opacity +
      '" ' +
      more +
      '/>';
    const line = (d, color, width, a = 1, more = '') => path(d, 'none', color, width, a, more);
    const group = (id, content, more = '') => '<g id="' + id + '" ' + more + '>\n' + content + '\n</g>';
    const soft = (d, col, w, a = 1) => line(d, col, w, a, 'filter="url(#soft)"');
    def.push(
      '<filter id="soft" x="-50%" y="-50%" width="200%" height="200%" color-interpolation-filters="sRGB"><feGaussianBlur stdDeviation="3.9"/></filter>',
    );
    fog('glow', b);
    fog('frost', c);
    fog('gold', g);
    fog('shine', white);
    const down = 'x1="0" y1="0" x2="0" y2="1"';
    gradient('side', [
      [0, ice],
      [3, c],
      [7, b],
      [21, blue],
      [40, deep],
      [52, ink],
      [61, deep],
      [82, b],
      [94, mix(b, g, 0.41)],
      [98, g],
      [100, sun],
    ]);
    gradient('edge', [
      [0, ice],
      [4, c],
      [22, mid],
      [38, mix(c, white, 0.48)],
      [54, ice],
      [69, mid],
      [80, ice],
      [91, sun],
      [98, g],
      [100, white],
    ]);
    gradient('corner', [
      [0, b, 0.1],
      [25, c, 0.4],
      [45, ice, 0.9],
      [60, c, 0.83],
      [75, white, 0.5],
      [100, b, 0.18],
    ]);
    gradient('goldBevel', [
      [0, g, 0],
      [64, g, 0.35],
      [85, g, 0.94],
      [95, sun],
      [100, white],
    ]);
    gradient(
      'front',
      [
        [0, ice, 0.8],
        [13, mid, 0.23],
        [36, b, 0],
        [80, deep, 0.2],
        [96, mid, 0.58],
        [100, ice, 0.88],
      ],
      down,
    );
    gradient(
      'flash',
      [
        [0, white, 0],
        [28, ice, 0.21],
        [46, c, 0.08],
        [80, white, 0],
      ],
      'x1="0" y1="0.1" x2="0.75" y2="1"',
    );
    radial(
      'top',
      happy
        ? [
            [0, ink],
            [45, mix(ink, deep, 0.26)],
            [66, deep],
            [87, mid],
            [100, ice],
          ]
        : [
            [0, mix(b, c, 0.38)],
            [58, mix(b, c, 0.5)],
            [86, c],
            [100, ice],
          ],
    );
    radial('second', [
      [0, deep],
      [41, blue],
      [69, b],
      [100, c],
    ]);
    radial('third', [
      [0, ink],
      [50, deep],
      [79, blue],
      [100, b],
    ]);

    // Each slab has independent upper, lower and vertical facets.
    const layers = [
      {
        id: 'base',
        surface: 'third',
        x: 53,
        y: 346,
        z: 453,
        t: 374,
        m: 263,
        f: 447,
        h: 66,
        back: 'M53 346 Q53 343 61 339 L130 305 Q140 300 151 305 L341 400 Q347 403 348 410 L348 423 L446 375 Q452 371 453 374',
        lip: 'M53 346 Q53 350 62 354 L249 445 Q263 452 276 445 L348 411 L348 423 L446 377 Q453 374 453 374',
        returnEdge: 'Q453 374 446 377 L348 423 L348 411 L276 445 Q263 452 249 445 L62 354 Q53 350 53 346',
        body: 'M53 346 Q53 350 62 354 L249 445 Q263 452 276 445 L348 411 L348 423 L446 377 Q453 374 453 374 L453 418 Q453 427 444 431 L276 512 Q263 519 249 512 L63 420 Q53 415 53 407 Z',
        sill: 'M53 407 Q53 415 63 420 L249 512 Q263 519 276 512 L444 431 Q453 427 453 418',
        facets: 'M55 411 L126 377 M64 414 L149 374 M449 423 L402 400 M348 411 V425',
        depth: 0.51,
      },
      {
        id: 'center',
        surface: 'second',
        x: 149,
        y: 217,
        z: 534,
        t: 250,
        m: 375,
        f: 322,
        h: 64,
        back: 'M149 217 Q149 211 156 214 L287 278 L287 273 Q287 268 294 265 L426 202 Q436 197 447 202 L526 242 Q534 246 534 250',
        lip: 'M149 217 L287 285 L287 275 Q287 278 296 282 L363 317 Q376 324 389 318 L526 255 Q534 251 534 250',
        returnEdge: 'Q534 251 526 255 L389 318 Q376 324 363 317 L296 282 Q287 278 287 275 L287 285 L149 217',
        body: 'M149 217 L287 285 L287 275 Q287 278 296 282 L363 317 Q376 324 389 318 L526 255 Q534 251 534 250 L534 298 Q534 304 526 309 L375 383 Q363 390 351 384 L158 289 Q149 284 149 277 Z',
        sill: 'M149 277 Q149 284 158 289 L351 384 Q363 390 375 383 L526 309 Q534 304 534 298',
        facets: 'M150 280 L209 251 M158 284 L218 255 M531 304 L476 277 M287 276 V287 M363 321 V383',
        depth: 0.17,
      },
      {
        id: 'crown',
        surface: 'top',
        x: 123,
        y: 121,
        z: 431,
        t: 121,
        m: 278,
        f: 194,
        h: 55,
        back: 'M123 121 Q123 115 134 110 L265 49 Q278 42 291 49 L420 110 Q431 115 431 121',
        lip: 'M123 121 Q123 125 134 130 L265 192 Q278 198 291 192 L420 130 Q431 125 431 121',
        returnEdge: 'Q431 125 420 130 L291 192 Q278 198 265 192 L134 130 Q123 125 123 121',
        body: 'M123 121 Q123 125 134 130 L265 192 Q278 198 291 192 L420 130 Q431 125 431 121 L431 166 Q431 174 420 179 L291 242 Q278 249 265 242 L134 179 Q123 174 123 166 Z',
        sill: 'M123 166 Q123 174 134 179 L265 242 Q278 249 291 242 L420 179 Q431 174 431 166',
        facets: 'M126 171 L214 132 M133 178 L220 137 M427 172 L339 132 M420 178 L337 138',
        depth: 0.04,
      },
    ];
    function slab(s) {
      const { id, x, y, z, t, m, f, h, back, lip, body, sill, facets } = s;
      const mask = id + '-clip';
      def.push('<clipPath id="' + mask + '"><path d="' + body + '"/></clipPath>');
      const lid = back + ' ' + s.returnEdge + ' Z',
        edge = back + ' ' + lip + ' ' + sill;
      const verts = [
        'M53 346V407 M453 374V418 M263 448V516',
        'M149 217V277 M534 250V298 M375 321V382',
        'M123 121V166 M431 121V166 M278 195V245',
      ][layers.indexOf(s)];
      const bevel = (a, k, width, height, paintName) =>
        '<rect x="' +
        (a - width / 2) +
        '" y="' +
        k +
        '" width="' +
        width +
        '" height="' +
        height +
        '" fill="' +
        paint(paintName) +
        '"/>';
      const side =
        path(body, paint('side')) +
        path(body, ink, 'none', 1, s.depth) +
        '<g clip-path="url(#' +
        mask +
        ')">' +
        path(body, paint('front')) +
        soft(sill, mid, 21, 0.55) +
        soft(lip, deep, 24, 0.72) +
        line(facets, ice, 1.7, 0.38) +
        soft(facets, b, 6, 0.6) +
        line(sill, mid, 13, 0.51) +
        line(sill, white, 2.5, 0.72, 'transform="translate(0 -5)"') +
        bevel(x + 7, y, 23, h + 16, 'corner') +
        bevel(z - 14, t - 8, 33, h + 15, 'goldBevel') +
        bevel(m, f - 6, 26, h + 12, 'corner') +
        line(
          'M' +
            (m - 8) +
            ' ' +
            (f + 2) +
            'v' +
            (h - 7) +
            ' M' +
            (x + 13) +
            ' ' +
            y +
            'v' +
            h +
            ' M' +
            (z - 16) +
            ' ' +
            t +
            'v' +
            h,
          ice,
          2,
          0.66,
        ) +
        halo('frost', m, f + h - 5, 30, 19) +
        halo('shine', m, f + h - 5, 13, 10) +
        halo('gold', z, t + 8, 39, 30, 0.74) +
        halo('gold', z, t + 50, 31, 20, 0.74) +
        '</g>' +
        line(verts, paint('edge'), 2.9, 0.92);
      const cap =
        path(lid, paint(s.surface)) +
        path(lid, paint('flash')) +
        line(back, ice, 1.6, 0.62, 'transform="translate(0 6)"') +
        line(lip, ice, 1.55, 0.55, 'transform="translate(0 -4)"') +
        soft(edge, paint('edge'), 7, 0.55) +
        line(edge, paint('edge'), 3.3) +
        line(edge, white, 1.2, 0.95) +
        line(lip, ice, 1.6, 0.94) +
        halo('gold', z - 3, t, 32, 26, 0.55) +
        halo('shine', z - 3, t, 10, 7) +
        halo('shine', m, f, 35, 9, 0.8) +
        halo('frost', x, y + 5, 14, 16, 0.52) +
        halo('shine', x + 2, y, 8, 6, 0.91);
      return group(id, soft(edge, b, 13, 0.42) + side + cap);
    }
    function face() {
      const smile = 'M212 123 C215 97 238 97 242 123 M314 123 C318 97 341 97 344 123 M261 134 Q278 153 295 134';
      return group(
        'smile',
        soft(smile, c, 14, 0.85) +
          line(smile, c, 10) +
          line(smile, ice, 5.5, 0.96) +
          halo('gold', 209, 137, 19, 7, 0.92) +
          halo('gold', 348, 137, 19, 7, 0.92),
      );
    }
    const core = group(
      'glass-stack',
      layers.map(slab).join('\n') + (happy ? face() : ''),
      'stroke-linecap="round" stroke-linejoin="round"',
    );
    function surroundings() {
      radial('floorFade', [
        [0, white, 0.9],
        [43, white, 0.6],
        [98, white, 0],
      ]);
      def.push('<mask id="floor"><ellipse cx="600" cy="297" rx="358" ry="112" fill="url(#floorFade)"/></mask>');
      let grid = '';
      for (let i = -15; i <= 15; i++) {
        grid += 'M230 ' + (175 + 22 * i) + 'l740 246 M230 ' + (421 + 22 * i) + 'l740 -246 ';
      }
      const floor = group(
        'projection',
        line(grid, b, 0.95, 0.63, 'mask="url(#floor)"') +
          halo('glow', 592, 324, 134, 34, 0.8) +
          halo('glow', 592, 324, 52, 13, 0.84) +
          halo('frost', 592, 324, 19, 6, 0.3) +
          halo('glow', 600, 213, 218, 141, 0.14),
      );
      const route = 'M402 149 H439 V174 H542 M375 260 V280 H428 V262 H485 M823 161 V205 H720';
      const trails = line(route, mid, 1.2, 0.69, 'stroke-dasharray="3.5 4"');
      function cube(x, y, s) {
        const d = 'M-15 -8 L0 -15 15 -8 V9 L0 17 -15 9 Z M-15 -8 L0 0 15 -8 M0 0 V17';
        return (
          '<g transform="translate(' +
          x +
          ' ' +
          y +
          ') scale(' +
          s +
          ')">' +
          halo('glow', 0, 0, 31, 31, 0.73) +
          path('M-15 -8 L0 -15 15 -8 0 0Z', paint('top')) +
          path('M-15 -8 L0 0 15 -8 V9 L0 17 -15 9 Z', paint('side')) +
          line('M-15 9 L0 1 L15 9 M0 -15 V1', c, 0.6, 0.65) +
          line(d, paint('edge'), 1.55) +
          line(d, ice, 0.57) +
          halo('gold', 14, -7, 8, 11, 0.87) +
          halo('shine', 0, 15, 6, 5) +
          '</g>'
        );
      }
      let stars = '';
      for (const [x, y, s] of [
        [332, 103, 1.15],
        [905, 199, 0.9],
        [431, 87, 0.4],
        [765, 136, 0.38],
        [287, 207, 0.33],
        [737, 282, 0.38],
      ]) {
        stars +=
          '<g transform="translate(' +
          x +
          ' ' +
          y +
          ') scale(' +
          s +
          ')">' +
          halo('gold', 0, 0, 8, 8, 0.59) +
          path('M-8 0L-1.2 -.85 0 -8 1 -.85 8 0 1 .85 0 8 -1 .85Z', sun) +
          halo('shine', 0, 0, 2.1, 2.1) +
          '</g>';
      }
      return (
        floor + group('connections', trails + cube(396, 141, 1) + cube(369, 256, 0.52) + cube(822, 161, 0.86) + stars)
      );
    }
    const scene = banner ? surroundings() + '<g transform="translate(443 36) scale(.555)">' + core + '</g>' : core;
    const id = happy ? 'Clumsy is ready' : 'Clumsy Inference';
    const size = banner
      ? 'width="1200" height="400" viewBox="0 0 1200 400"'
      : 'width="544" height="544" viewBox="21 8 544 544"';
    return (
      '<svg xmlns="http://www.w3.org/2000/svg" ' +
      size +
      ' role="img" aria-labelledby="title">\n<title id="title">' +
      id +
      '</title>\n<defs>\n' +
      def.join('\n') +
      '\n</defs>\n' +
      scene +
      '\n</svg>\n'
    );
  }
  return { defaults, svg, mix };
})();
if (typeof module !== 'undefined' && module.exports) module.exports = GlassMark;
