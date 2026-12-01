/* Minimal interactions — no frameworks, no gratuitous animation. */

(function () {
  "use strict";

  // Year stamp in the footer.
  var yearEl = document.getElementById("year");
  if (yearEl) yearEl.textContent = String(new Date().getFullYear());

  // Active section highlight in the top navigation.
  var links = Array.prototype.slice.call(
    document.querySelectorAll(".nav-links a[data-nav]")
  );
  var sections = links
    .map(function (a) {
      return document.getElementById(a.getAttribute("data-nav"));
    })
    .filter(Boolean);

  if (sections.length && "IntersectionObserver" in window) {
    var visible = new Set();
    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (e) {
          if (e.isIntersecting) visible.add(e.target.id);
          else visible.delete(e.target.id);
        });
        // Highlight the topmost visible section.
        var current = null;
        for (var i = 0; i < sections.length; i++) {
          if (visible.has(sections[i].id)) {
            current = sections[i].id;
            break;
          }
        }
        links.forEach(function (a) {
          a.classList.toggle(
            "active",
            current !== null && a.getAttribute("data-nav") === current
          );
        });
      },
      { rootMargin: "-20% 0px -60% 0px", threshold: 0 }
    );
    sections.forEach(function (s) {
      observer.observe(s);
    });
  }

  // Copy the install commands.
  var copyBtn = document.getElementById("copy-btn");
  if (copyBtn && navigator.clipboard) {
    copyBtn.addEventListener("click", function () {
      var text = copyBtn.getAttribute("data-copy") || "";
      navigator.clipboard.writeText(text).then(
        function () {
          var old = copyBtn.textContent;
          copyBtn.textContent = "Copied";
          setTimeout(function () {
            copyBtn.textContent = old;
          }, 1600);
        },
        function () {
          copyBtn.textContent = "Select manually";
        }
      );
    });
  }
})();
