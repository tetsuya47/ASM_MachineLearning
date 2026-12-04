/* Presentation-only browser behaviour: keyboard search and responsive charts. */
(function () {
  function fitCharts() {
    if (!window.Plotly) return;
    document.querySelectorAll('.js-plotly-plot').forEach(function (plot) {
      if (!plot.offsetWidth || !plot.offsetHeight || !plot._fullLayout) return;
      var isStock = !!plot.closest('.asm-stock-chart');
      if (isStock) {
        var height = window.innerWidth < 600 ? 335 : 420;
        if (plot.layout.height !== height) window.Plotly.relayout(plot, {height: height, 'margin.l': 8, 'margin.r': window.innerWidth < 600 ? 43 : 62});
      }
      window.Plotly.Plots.resize(plot);
    });
  }
  var timer;
  window.addEventListener('resize', function () { clearTimeout(timer); timer = setTimeout(fitCharts, 130); });
  document.addEventListener('click', function (e) {
    if (e.target.closest('.nav-link,.asm-top-link,.asm-segmented,.asm-icon-button,.asm-mobile-theme')) setTimeout(fitCharts, 250);
  });
  document.addEventListener('keydown', function (e) {
    var tablist = e.target.closest('[role="tablist"]');
    if (tablist && e.target.matches('button[role="tab"]') && ['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) {
      var tabs = Array.from(tablist.querySelectorAll('button[role="tab"]'));
      var index = tabs.indexOf(e.target);
      var next = e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 : (index + (e.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
      e.preventDefault();
      tabs[next].focus();
      tabs[next].click();
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
      var search = document.querySelector('#global-ticker-jump input');
      if (search) { e.preventDefault(); search.focus(); }
    }
  });
  window.addEventListener('load', function () { setTimeout(fitCharts, 800); });
})();
