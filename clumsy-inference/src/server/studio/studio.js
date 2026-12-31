/* Add one dictionary per locale and register a language option in Settings. */
const translations = {
  th: { ...BaseTH, ...TrainingTH, ...PlacementTH, ...MediaTH, ...LibraryTH, ...EngineeringTH, ...CoreTH },
};
const Localize = () => ({
  lang: 'en',
  tr(value) {
    const dict = translations[this.lang];
    return dict && Object.hasOwn(dict, value) ? dict[value] : value;
  },
  initLanguage() {
    try {
      if (localStorage.getItem('clumsy.locale') === 'th') this.lang = 'th';
    } catch {}
    document.documentElement.lang = this.lang;
  },
  changeLanguage(value) {
    this.lang = value === 'th' ? 'th' : 'en';
    this.translateText();
    this.translateMedia();
    document.documentElement.lang = this.lang;
    try {
      localStorage.setItem('clumsy.locale', this.lang);
    } catch {
      this.toast('Language changed for this tab only.');
    }
  },
});

function studioComponent(base) {
  for (const component of [
    Localize(),
    Catalog(),
    Media(),
    Training(),
    Placement(),
    LibraryUI(),
    Engineering(),
    Operations(),
    Conversations(),
    Diagnostics(),
  ]) {
    Object.defineProperties(base, Object.getOwnPropertyDescriptors(component));
  }
  return Appearance.attach(base);
}
