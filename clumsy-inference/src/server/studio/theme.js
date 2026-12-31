/*
 * Appearance is per browser origin. Only one small, versioned JSON record is kept.
 * The host does not need an endpoint, a dependency or a user profile.
 */
const Appearance = (() => {
  const key = 'clumsy.inference.appearance.v1';
  const presets = [
    { id: 'glacier', name: 'Glacier', ...GlassMark.defaults },
    { id: 'iris', name: 'Iris', body: '#7750ff', light: '#ccb3ff', rim: '#c0acff' },
    { id: 'aurora', name: 'Aurora', body: '#009f9a', light: '#60ffcc', rim: '#bc9aff' },
    { id: 'ember', name: 'Ember', body: '#fa591e', light: '#ffd38c', rim: '#ff836f' },
    { id: 'rose', name: 'Rose', body: '#de398c', light: '#ffbddd', rim: '#ffb568' },
    { id: 'slate', name: 'Slate', body: '#677b99', light: '#e0e8f4', rim: '#96b4d7' },
  ];
  const fields = [
    { id: 'body', name: 'Glass' },
    { id: 'light', name: 'Glow' },
    { id: 'rim', name: 'Edge' },
  ];
  const valid = (value) => typeof value === 'string' && /^#[0-9a-f]{6}$/i.test(value);
  const colors = (p) => ({ body: p.body, light: p.light, rim: p.rim });
  const defaults = () => ({ id: presets[0].id, custom: null, smile: true });
  const clone = (t) => ({ id: t.id, custom: t.custom ? colors(t.custom) : null, smile: t.smile });
  const active = (t) => (t.id === 'custom' && t.custom) || presets.find((p) => p.id === t.id) || presets[0];

  function load() {
    try {
      const raw = JSON.parse(localStorage.getItem(key));
      if (!raw) return defaults();
      const custom = fields.every((f) => valid(raw.custom?.[f.id])) ? colors(raw.custom) : null;
      const id = presets.some((p) => p.id === raw.id) || (raw.id === 'custom' && custom) ? raw.id : presets[0].id;
      return { id, custom, smile: raw.smile !== false };
    } catch {
      return defaults();
    }
  }
  function save(t) {
    try {
      localStorage.setItem(key, JSON.stringify(clone(t)));
      return true;
    } catch {
      return false;
    }
  }
  const { mix } = GlassMark;
  function luminance(hex) {
    const v = [1, 3, 5]
      .map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
      .map((x) => (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4));
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
  }
  function lighten(value, minimum) {
    for (let n = 0; n < 100; n += 4) {
      const adjusted = mix(value, '#ffffff', n / 100);
      if (luminance(adjusted) >= minimum) return adjusted;
    }
    return '#ffffff';
  }
  function tokens(p) {
    const { body, light, rim } = p;
    // Keep controls readable even when the user chooses black for every stop.
    return {
      bg: mix('#0e0f12', body, 0.033),
      rail: mix('#141519', body, 0.048),
      surface: mix('#1a1b20', body, 0.068),
      hover: mix('#23262c', body, 0.086),
      line: mix('#292b31', body, 0.066),
      edge: mix('#373a43', body, 0.089),
      tint: body,
      accent: lighten(mix(body, light, 0.46), 0.31),
      ice: lighten(mix(mix(light, body, 0.18), '#ffffff', 0.14), 0.5),
      rim: lighten(mix(rim, '#ffffff', 0.2), 0.49),
    };
  }
  function apply(p) {
    for (const [name, value] of Object.entries(tokens(p))) {
      document.documentElement.style.setProperty('--' + name, value);
    }
  }
  const url = (source) => 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(source);

  function initState() {
    const initial = load();
    return {
      presets,
      fields,
      theme: initial,
      editing: clone(initial),
      previewSmile: false,
      markURL: '',
      smileURL: '',
      welcomeURL: '',
      readyURL: '',
      get palette() {
        return active(this.editing);
      },
      get themeName() {
        return this.palette.name || 'Custom';
      },
      get previewURL() {
        return this.previewSmile ? this.readyURL : this.welcomeURL;
      },
      get paletteList() {
        return this.editing.custom
          ? [...this.presets, { id: 'custom', name: 'Custom', ...this.editing.custom }]
          : this.presets;
      },
      get brandURL() {
        return this.loaded && this.editing.smile ? this.smileURL : this.markURL;
      },
      get chatArt() {
        return this.editing.smile ? this.readyURL : this.welcomeURL;
      },
      swatches(p) {
        return { '--one': p.body, '--two': p.light, '--three': p.rim };
      },
      paintTheme() {
        apply(this.palette);
        clearTimeout(this.artTimer);
        this.drawArt();
      },
      drawArt() {
        const p = this.palette;
        this.markURL = url(GlassMark.svg(p, false, false));
        this.smileURL = url(GlassMark.svg(p, false, true));
        this.welcomeURL = url(GlassMark.svg(p, true, false));
        this.readyURL = url(GlassMark.svg(p, true, true));
        const icon = document.querySelector('link[rel="icon"]');
        if (icon) icon.href = this.markURL;
      },
      chooseTheme(t) {
        this.editing.id = t.id;
        this.paintTheme();
      },
      colorValue(field) {
        return this.palette[field.id];
      },
      hexValue(field) {
        return this.colorValue(field).toUpperCase();
      },
      setColor(field, event) {
        const value = event.target.value.trim().replace(/^#?/, '#').toLowerCase();
        if (!valid(value)) return;
        this.editing.custom = { ...colors(this.palette), [field.id]: value };
        this.editing.id = 'custom';
        apply(this.palette);
        clearTimeout(this.artTimer);
        this.artTimer = setTimeout(() => this.drawArt(), 55);
      },
      finishHex(field, event) {
        this.setColor(field, event);
        event.target.value = this.hexValue(field);
      },
      appearance() {
        this.editing = clone(this.theme);
        this.previewSmile = !!this.loaded && this.editing.smile;
        this.open('appearance');
      },
      saveAppearance() {
        this.theme = clone(this.editing);
        const persisted = save(this.theme);
        this.close();
        this.toast(
          persisted
            ? this.themeName + ' · ' + this.tr('Theme saved on this device.')
            : 'Theme applied for this tab. Browser storage is unavailable.',
        );
      },
      restoreAppearance() {
        this.editing = clone(this.theme);
        this.paintTheme();
      },
      resetAppearance() {
        this.editing = defaults();
        this.previewSmile = false;
        this.paintTheme();
      },
      exportSVG(banner) {
        const xml = GlassMark.svg(this.palette, banner, this.previewSmile);
        const a = document.createElement('a');
        a.download =
          'Clumsy-' +
          this.themeName.toLowerCase() +
          '-' +
          (this.previewSmile ? 'ready-' : '') +
          (banner ? 'banner' : 'logo') +
          '.svg';
        a.href = URL.createObjectURL(new Blob([xml], { type: 'image/svg+xml;charset=utf-8' }));
        document.body.append(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href), 30000);
      },
    };
  }
  // Preserve getters so Alpine observes palette, artwork and preview changes.
  function attach(component) {
    return Object.defineProperties(component, Object.getOwnPropertyDescriptors(initState()));
  }
  return { attach, load, save, tokens, luminance, presets };
})();
if (typeof module !== 'undefined' && module.exports) module.exports = Appearance;
