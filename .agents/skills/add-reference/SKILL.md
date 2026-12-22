---
name: add-reference
description: >-
  Add an article to the Biotite bibliography (doc/references.bib) via the
  Zotero Web API. Use when a docstring, tutorial or gallery example needs to
  cite an article that is not in the bibliography yet.
---

# Add a reference to the bibliography

`doc/references.bib` is not edited by hand:
It is exported from the *Biotite* [Zotero](https://www.zotero.org/) group
library by a local *Zotero* installation with the *Better BibTeX* plugin, as
described in `doc/contribution/documentation.rst`.
Hence, a new article is added to the group library via the
[Zotero Web API](https://www.zotero.org/support/dev/web_api/v3/start).
A maintainer exports the file afterwards.

The group library has the ID `5533833`.
All requests below use the base URL `https://api.zotero.org/groups/5533833`
and the header `Zotero-API-Version: 3`.
Reading is public, writing requires an API key.

## API key

The API key is stored in the environment variable `ZOTERO_BIOTITE_API_KEY`.
The key itself must never appear in your context:

- Only use the variable inside the `curl` command shown below, where the
  shell expands it.
- Never display its value, e.g. via `echo`, `printenv`, `env` or `set`,
  and never write it to a file.
- Never run `curl` with `-v`, `--verbose`, `--trace` or `--trace-ascii`,
  as these print the request headers.
- To check that the key is available, run
  `[ -n "${ZOTERO_BIOTITE_API_KEY:+x}" ] && echo set || echo unset`.

If the variable is unset, do not look for the key elsewhere:
Tell the user which article is missing, so that a maintainer can add it.

## Steps

1. Check that the article is missing:
   Search `doc/references.bib` for its DOI and the group library for its title.

   ```console
   $ curl -sS -H "Zotero-API-Version: 3" \
       "https://api.zotero.org/groups/5533833/items?q=<title>&format=json"
   ```

   If the article is only in the library, skip to step 5.

2. Get the metadata from `https://api.crossref.org/works/<DOI>` instead of
   writing it from memory.

3. Choose the collection that fits the article.

   | Collection | Key        | Content                                   |
   | ---------- | ---------- | ----------------------------------------- |
   | `methods`  | `I4LTJ6ZQ` | Cited methods, software and formats       |
   | `examples` | `RSSLBQDH` | Applications shown in the example gallery |
   | `meta`     | `5A49Q5LD` | Articles about *Biotite* itself           |

4. Write the item into a temporary JSON file and send it.
   The file contains a list with one object per article.
   An empty object for an item type is available at
   `https://api.zotero.org/items/new?itemType=journalArticle`.
   Fields that are not known can be omitted.

   ```json
   [
     {
       "itemType": "journalArticle",
       "title": "Basic Local Alignment Search Tool",
       "creators": [
         {
           "creatorType": "author",
           "firstName": "Stephen F.",
           "lastName": "Altschul"
         }
       ],
       "publicationTitle": "Journal of Molecular Biology",
       "volume": "215",
       "issue": "3",
       "pages": "403-410",
       "date": "1990-10-05",
       "DOI": "10.1016/S0022-2836(05)80360-2",
       "ISSN": "0022-2836",
       "collections": ["I4LTJ6ZQ"]
     }
   ]
   ```

   ```console
   $ curl -sS -X POST "https://api.zotero.org/groups/5533833/items" \
       -H "Zotero-API-Version: 3" \
       -H "Zotero-API-Key: $ZOTERO_BIOTITE_API_KEY" \
       -H "Content-Type: application/json" \
       --data @<file>
   ```

   The response lists each item under `successful` or `failed`.
   Report a failure to the user instead of retrying with changed metadata.

5. Cite the article with the `:footcite:` role.
   The citation key has the form `<Author><year>`, e.g. `Altschul1990`,
   where the author is the last name of the first author.
   If `doc/references.bib` already contains this key, *Better BibTeX* appends
   a letter to the new one.

6. Tell the user that `doc/references.bib` needs to be exported from *Zotero*
   and which citation key you expect.
   Until then the documentation build reports the citation as missing.
