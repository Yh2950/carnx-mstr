"""
CARN-X  --  page behaviour that CSS alone cannot do  (presentation only)
=======================================================================
Four small things, all optional. If the script never runs, every screen still
shows and works in full:

* on a phone, close the menu drawer after a section is picked;
* start a newly picked section from its top;
* dismiss a chart tooltip when the page scrolls, so it cannot stay on screen
  and cover the content below;
* mark the page as Hebrew, for screen readers and hyphenation.

Delivery: ``st.html(..., unsafe_allow_javascript=True)`` with a base64 payload.
Streamlit passes the body through DOMPurify, which empties a ``<script>`` that
holds even one literal ``<``; base64 has none. Two earlier routes (patching
Streamlit's installed ``index.html`` and a component iframe) failed silently on
Streamlit Community Cloud, so keep this one. ``window.__cxShell`` makes a rerun
a no-op.
"""

from __future__ import annotations

_ENGINE = r"""
(function(){
  if(window.__cxShell) return; window.__cxShell=true;
  var d=document;
  d.documentElement.setAttribute('lang','he');

  function narrow(){ return window.matchMedia('(max-width: 900px)').matches; }
  function closeDrawer(){
    var bar=d.querySelector('[data-testid=stSidebar]');
    if(!bar || bar.getAttribute('aria-expanded')!=='true') return;
    var b=d.querySelector('[data-testid=stSidebarCollapseButton] button')
       || d.querySelector('[data-testid=stSidebarCollapseButton]');
    if(b) b.click();
  }
  function toTop(){
    var m=d.querySelector('[data-testid=stMain]');
    if(m) m.scrollTop=0;
    window.scrollTo(0,0);
  }
  // a click on the label, not "change": the widget handles its own state and the
  // native event does not always reach the document
  d.addEventListener('click', function(e){
    var t=e.target;
    if(!t || !t.closest || !t.closest('.st-key-cx_nav label')) return;
    setTimeout(toTop, 60);
    if(narrow()) setTimeout(closeDrawer, 180);
  }, true);

  function hideTip(){
    var t=d.getElementById('vg-tooltip-element');
    if(t) t.classList.remove('visible');
  }
  d.addEventListener('scroll', hideTip, {capture:true, passive:true});
  d.addEventListener('touchstart', function(e){
    if(!(e.target.closest && e.target.closest('[data-testid=stVegaLiteChart]'))) hideTip();
  }, {capture:true, passive:true});
})();
"""


def render() -> None:
    """Mount the script. Call once per script run, after ``inject_theme()``."""
    try:
        import base64

        import streamlit as st

        b64 = base64.b64encode(_ENGINE.encode("utf-8")).decode("ascii")
        st.html(f'<script>eval(atob("{b64}"))</script>', unsafe_allow_javascript=True)
    except Exception:  # a cosmetic enhancement must never break the app
        pass
