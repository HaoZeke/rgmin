;; ox-rst calls org-element-type-p, which arrived in Org 9.7. When
;; the built-in Org is older, install a release from GNU ELPA before
;; ox-rst is byte-compiled against it. A built-in Org 9.7 or newer
;; stays. After a fixed-width block that ends in a newline, Org 9.7
;; counts one more blank line than Org 9.8. The filter below recounts
;; those lines the way Org 9.8 does.
(require 'package)
(add-to-list 'package-archives '("gnu" . "https://elpa.gnu.org/packages/") t)
(add-to-list 'package-archives '("melpa" . "https://melpa.org/packages/") t)
(setq package-install-upgrade-built-in t)
(package-initialize)

(defconst rgmin-docs-org-min '(9 7)
  "Oldest Org release that defines org-element-type-p.")

(unless (package-installed-p 'org rgmin-docs-org-min)
  (package-refresh-contents)
  (let ((desc (cadr (assq 'org package-archive-contents))))
    (unless desc
      (error "Org is missing from GNU ELPA"))
    (unless (version-list-<= rgmin-docs-org-min (package-desc-version desc))
      (error "GNU ELPA Org %s is older than 9.7"
             (package-version-join (package-desc-version desc))))
    (package-install desc)))

;; Prefer the ELPA release over the built-in Org on load-path.
(let* ((descs (cdr (assq 'org package-alist)))
       (dir (and descs (package-desc-dir (car descs)))))
  (when (and (stringp dir) (file-directory-p dir))
    (setq load-path (cons dir (delete dir load-path)))))

(require 'org-element)
(unless (fboundp 'org-element-type-p)
  (error "Org %s has no org-element-type-p" (org-version)))
(message "Using Org %s" (org-version))

(unless (package-installed-p 'ox-rst)
  (unless package-archive-contents
    (package-refresh-contents))
  (package-install 'ox-rst))

(require 'ox-rst)
(require 'ox-publish)

(defun rgmin-docs--buffer-pos (value)
  "Return VALUE as a buffer position, or nil."
  (cond ((integerp value) value)
        ((markerp value) (marker-position value))))

(defun rgmin-docs-fixed-width-following-blanks (element)
  "Return the blank lines after fixed-width ELEMENT, or nil.
Org 9.7 starts `count-lines' at the end of the last fixed-width
line, so the newline that ends that line is included. Org 9.8
starts on the next line and counts only the blank lines before
the next element. Both store the end of that span in `:end'.
Recount from the line after the block up to `:end'. That is the
Org 9.8 count on either release, including a release that
already counts this way."
  (save-excursion
    (save-restriction
      (widen)
      (let ((start (rgmin-docs--buffer-pos
                    (org-element-property :post-affiliated element)))
            (limit (rgmin-docs--buffer-pos
                    (org-element-property :end element))))
        (when (and start limit (<= start limit))
          (goto-char start)
          (while (and (< (point) limit)
                      (looking-at-p "[ \t]*:\\( \\|$\\)"))
            (let ((before (point)))
              (forward-line 1)
              (when (= (point) before)
                (goto-char limit))))
          (count-lines (point) limit))))))

(defun rgmin-docs-fix-fixed-width-blanks (tree backend _info)
  "Give fixed-width blocks in TREE the blank lines Org 9.8 emits.
ox-rst keeps the parser's `:post-blank', and at least one. For a
block that ends in a newline, Org 9.7 stores one more than the
blank lines that follow it. With no following blank line both
releases write one blank line; with one or two, the Org 9.7
export writes two or three. Store the recounted value. On the
rst backend keep the one-line minimum ox-rst applies, so a block
with no following blank line gets one and a block with one or
two keeps exactly that many. Return TREE."
  (org-element-map tree 'fixed-width
    (lambda (element)
      (let ((blanks (rgmin-docs-fixed-width-following-blanks element)))
        (when blanks
          (when (eq backend 'rst)
            (setq blanks (max 1 blanks)))
          (org-element-put-property element :post-blank blanks)))))
  tree)

(add-to-list 'org-export-filter-parse-tree-functions
             #'rgmin-docs-fix-fixed-width-blanks)

;; Define the Publishing Project
(setq org-publish-project-alist
      '(("sphinx-rst"
         :base-directory "./orgmode/"
         :base-extension "org"
         :publishing-directory "./source/"
         :publishing-function org-rst-publish-to-rst
         :recursive t
         :headline-levels 4)))

;; Run the publish
(org-publish "sphinx-rst" t)
