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

  /* Keep root document color-scheme & scrollbar synced with light/dark theme. */
  (function syncRootTheme() {
    function apply() {
      var root = document.getElementById('app-root');
      if (!root) return;
      var dark = root.classList.contains('asm-theme-dark');
      document.documentElement.style.colorScheme = dark ? 'dark' : 'light';
      document.body.style.background = dark ? '#11151b' : '#f6f7f9';
    }
    function start() {
      apply();
      var root = document.getElementById('app-root');
      if (!root) { setTimeout(start, 150); return; }
      new MutationObserver(apply).observe(root, {attributes: true, attributeFilter: ['class']});
    }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
  })();

  /* Live WebSocket bridge to /api/v1/ws/realtime for zero-reload status updates. */
  (function connectRealtimeWs() {
    if (!window.WebSocket || !window.location || !window.location.host) return;
    var proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    var url = proto + '//' + window.location.host + '/api/v1/ws/realtime';
    var retryMs = 3000;
    var liveTick = 0;
    var lastDisabled = null;
    var lastUpdatedAt = null;
    var lastBadgeLabel = null;
    var lastBadgeTip = null;
    function start() {
      var ws;
      try { ws = new WebSocket(url); } catch (e) { return; }
      ws.onopen = function () { retryMs = 3000; };
      ws.onmessage = function (ev) {
        try {
          var msg = JSON.parse(ev.data);
          var setProps = window.dash_clientside && window.dash_clientside.set_props;
          if (!setProps) return;
          if (msg.type === 'unavailable') {
            var errTip = msg.error || 'Dữ liệu DNSE tạm gián đoạn';
            if (document.getElementById('header-mode-badge') && errTip !== lastBadgeTip) {
              lastBadgeTip = errTip;
              setProps('header-mode-badge', {title: errTip});
            }
            if (document.getElementById('header-mode-label') && lastBadgeLabel !== 'DNSE Gián đoạn') {
              lastBadgeLabel = 'DNSE Gián đoạn';
              setProps('header-mode-label', {children: 'DNSE Gián đoạn'});
            }
            return;
          }
          if (msg.updated_at && msg.updated_at !== lastUpdatedAt && document.getElementById('topbar-session-info')) {
            lastUpdatedAt = msg.updated_at;
            setProps('topbar-session-info', {children: msg.updated_at});
          }
          if (typeof msg.is_market_open === 'boolean') {
            var nextDisabled = !msg.is_market_open;
            if (nextDisabled !== lastDisabled) {
              lastDisabled = nextDisabled;
              setProps('realtime-refresh-interval', {disabled: nextDisabled});
            }
          }
          if (msg.type === 'update' && msg.is_market_open) {
            liveTick += 1;
            setProps('live-data-tick-store', {data: liveTick});
          }
          if (document.getElementById('header-mode-badge')) {
            var sessionBadge = msg.is_market_open
              ? 'DNSE Live'
              : (msg.market_session_state === 'lunch_break'
                  ? 'DNSE · Nghỉ trưa'
                  : (msg.market_session_state === 'trading_holiday'
                      ? 'DNSE · Nghỉ lễ'
                      : 'DNSE · Đóng cửa'));
            var liveLabel = msg.realtime_connected
              ? sessionBadge
              : (msg.realtime_status === 'no_credentials' ? 'DNSE · Thiếu key' : 'DNSE · Chờ kết nối');
            var tip = (msg.data_source || 'DNSE OpenAPI') + ' · ' + (msg.market_session_label || '') + (msg.stale_reason ? ' · ' + msg.stale_reason : '');
            if (tip !== lastBadgeTip) {
              lastBadgeTip = tip;
              setProps('header-mode-badge', {title: tip});
            }
            if (document.getElementById('header-mode-label') && liveLabel !== lastBadgeLabel) {
              lastBadgeLabel = liveLabel;
              setProps('header-mode-label', {children: liveLabel});
            }
          }
        } catch (e) {}
      };
      ws.onclose = function () {
        setTimeout(start, retryMs);
        retryMs = Math.min(30000, retryMs * 2);
      };
      ws.onerror = function () { try { ws.close(); } catch (e) {} };
    }
    window.addEventListener('load', function () { setTimeout(start, 600); });
  })();
})();
