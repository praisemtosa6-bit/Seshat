# Seshat transcription guide

How every transcript in this project is written, whether it's typed from scratch,
corrected from a model's draft, or taken from reel subtitles. The model learns
exactly what we write, so the same sound must always be written the same way.

**The one rule: write what the speaker actually said, the way they said it.**

## 1. Words

| Situation | Write | Don't write |
|---|---|---|
| Short or casual forms | `nde`, `aise`, `eti`, `ndikuti` (as said) | `ndiye` when they said `nde` |
| L where standard spelling has R | `motele`, `umvele`, `akuyendela` (as pronounced) | `motere` when they said `motele` |
| R when they actually say R | `motere` | forcing every R into L |
| English words | normal English spelling: `graduate`, `counterfeit`, `school` | `gradyuweti`, `sukulu` (unless they said `sukulu`) |
| Chichewa prefix + English word | the prefix as its own word: `ma accounts`, `ma expenses`, `ma t-shirt` | `maaccounts`, `ma-expenses` |
| Slang / Malawian English | as said: `zimandibhowa`, `kwabweratu` | a "correct" version |
| Names, places, brands | as normally spelled: `Salima`, `NOCMA`, `FDH Bank`, `Monkey Bay` | phonetic guesses |
| Acronyms said letter by letter | capital letters: `FDH`, `NFRA` | `f d h` |

**Fast speech vs short forms.** If you can tell which words were said, write them in full even when
they're swallowed: a rushed "chifukwa chokuti" or "chifukwa chonena kuti" is still written
`chifukwa chokuti` / `chifukwa chonena kuti`, never `chfkuti` or `zfwkuti`. Only use a short spelling
when it's an established short form people would also *type*: `nde`, `aise`, `eti`.
Rule of thumb: would someone write it that way in a WhatsApp message? Then it's a short form.

Spelling inside Chichewa follows normal Chichewa spelling for sounds: `ch`, `ng'`, `dz`, `ts`, `mw`, `bw`, etc.
Keep the apostrophe in `ng'ombe`, `m'dim'di`, `don't`.

## 2. Numbers: words, as spoken

Write numbers in words, in the language the speaker used.

| They said | Write |
|---|---|
| "form four" | `form four` |
| "one fifty billion" | `one fifty billion` |
| "zana limodzi ndi makumi asanu" | `zana limodzi ndi makumi asanu` |
| "five thousand per litre" | `five thousand per litre` |

If you can't tell how a number was said, listen again; don't guess digits.

## 3. Repeats, false starts, fillers

Keep them. They're real speech.

- Repeats: `mafuta mafuta atha`
- Restarts: `tima timanena kuti`
- Fillers: `eh`, `ah`, `mmh`, `eeh`, `ehe`

These are the **speaker's own** fillers. A *listener's* "mmh", "eya", "ehe" said **underneath** someone
who is talking is left out: don't write it, don't tag it. Write it only when it's said on its own in a gap,
with nobody else talking (`ehe`, `eya zoona`). That keeps the rule simple and the same every time.

## 4. Non-speech tags (fixed list only)

Use only these, in square brackets, on their own:

| Tag | When |
|---|---|
| `[kuseka]` | laughter |
| `[music]` | music under or between speech |
| `[inaudible]` | a word or phrase you genuinely can't make out |
| `[crosstalk]` | two people talking over each other so neither is clear |
| `[noise]` | claps, mic bumps, door, etc. |

Don't invent new tags (`[kuseka pang'ono]` becomes `[kuseka]`).

One tag per sound, however many people or however long: two people laughing together is one `[kuseka]`.
Put it where it happens: `koma ine [kuseka] ndinati ayi`. Talking *while* laughing: write the words,
add `[kuseka]` next to them. Laughter so loud the words are lost: `[kuseka] [inaudible]`.
A clip that's only laughter: `[kuseka]` and save. It's dropped from speech-to-text training automatically.

## 5. Punctuation and case

- Lowercase everything except names, places, brands and acronyms.
- Put a `?` at the end of a clear question: `muli bwanji?`, `eti?`, `ndalakwa chani?`
  Speech-to-text training strips it, but the voice (TTS) needs it later to know when to
  sound like a question. If you're not sure it's a question, leave it out.
- No other punctuation (commas, full stops, exclamation marks). Apostrophes stay.

## 6. When unsure

1. Play it again, slower if needed.
2. Still unsure about one word → `[inaudible]` for that word, keep the rest.
3. More than half the clip unclear → skip the clip. A skipped clip costs nothing; a wrong one teaches the model mistakes.
