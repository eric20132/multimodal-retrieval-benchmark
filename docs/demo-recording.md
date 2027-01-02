# Recording and presenting the demo

The development browser supports Playwright video recording. A silent local
recording of the chat-and-evidence UI is saved at:

```text
data/demo_recordings/evidence-chat-demo.webm
```

It is 23.16 seconds, 1440 × 1080, approximately 4.39 MiB, with no audio. It shows
sending benchmark question 0, opening its ninth candidate page, sending question
6, and revisiting the first question's evidence. The clip uses saved EVIE
rankings, not fresh retrieval, answer generation or GPU inference. Source labels
remain visible. The saved file was checked for playable video metadata in the
browser. Recordings and raw captures are ignored under `data/`; they are not
included in a fresh clone or automatically published to GitHub.

## Version with a live, newly typed question

The extended clip is saved locally at:

```text
data/demo_recordings/evidence-chat-demo-with-live.mp4
```

It is 141.15 seconds (2 min 21 s), 1440 × 1080, H.264 MP4, approximately
1.6 MiB, with no audio. The first 23.16 seconds are the original saved-result
demo. The appended segment visibly selects live mode and types this new query:

> How do the pneumatic system and nitrogen bottle help shut down the system
> in an emergency?

This narrows and rephrases benchmark question 0; it is not an exact question in
the dataset and is not a heldout benchmark evaluation. The search used fresh
EVIE query encoding and full-corpus MaxSim on one Modal L40S, without a
reranker, agent or answer generator. Its top result was corpus 166, document
`AFD-100607-009.pdf`, viewer page 24. The clip opens that result for inspection.

Measured timings for this one cold request:

| Measurement | Seconds |
|---|---:|
| Query encoding | 0.94 |
| MaxSim scoring | 2.56 |
| Backend encoding + scoring | 3.51 |
| UI request + local previews, including initial startup/loading | 52.45 |

The combined clip retains the actual cold-request wait without speeding it up.
Only the redundant end of the live recording was removed, retaining its first
118 seconds. The complete raw live recording remains under
`data/demo_recordings/live/raw/`. The query, returned scores and timing audit
are in `data/demo_recordings/live_retrieval.json`; provenance and resource
shutdown metadata are in `data/demo_recordings/evidence-chat-demo-with-live.json`.
The temporary live UI was closed and its Modal App was verified stopped
with zero tasks. The ordinary saved-mode UI remains available separately.

For this extended clip, use a caption such as:

> Saved-result walkthrough followed by a newly typed question using live EVIE
> retrieval on Modal. The cold-start wait is retained. No answer generation.

## Tighter presentation cut

`data/demo_recordings/evidence-chat-demo-with-live-trimmed.mp4` is the concise
version for presentation: 97 seconds (1 min 37 s). It keeps source intervals
0:00–1:26 and 1:54–2:05 from the 2:21 combined clip. This removes the idle
1:26–1:54 section and ends after about four seconds of the enlarged evidence
page. The original combined clip is preserved. The actual first-request wait
is retained; this edit must not be described as a faster retrieval run.

## Record another take on a Mac

1. Start the local UI and open `http://127.0.0.1:7860`.
2. Choose **New chat**, prepare the example question, and resize the browser.
3. Press **Shift–Command–5**, choose **Record Selected Portion**, and frame the
   browser content. Leave the microphone off for a silent clip, or explicitly
   choose your microphone if you want narration.
4. Record the sequence: send a question, inspect a page, send a second question,
   revisit earlier evidence. Keep the saved/live mode label visible.
5. Stop using the menu-bar stop button or **Command–Control–Escape**. Trim the
   clip in QuickTime Player if necessary.

These are Apple's built-in screen-recording controls; no paid recorder is
needed. See [Apple's recording instructions](https://support.apple.com/en-us/102618).

## Add a video to GitHub

GitHub supports `.mp4`, `.mov` and `.webm` attachments. The supplied clip is below
10 MB. Browser codec compatibility can vary; MP4/H.264 is a useful alternative
if a viewer cannot play WebM.

1. Open a draft Issue or Pull Request description in the repository and drag
   the video into the editor. Uploading creates an attachment URL immediately;
   submitting the draft text is not required to obtain the URL.
2. Copy the generated `https://github.com/user-attachments/assets/...` URL.
3. Put that actual URL on a separate line under a **Demo** heading in README,
   together with a caption such as:

   > Saved EVIE ranking replay. The UI shows retrieved candidate pages and
   > source inspection; no live GPU search or answer generation is shown.

4. Preview the README and verify playback before committing it on the feature
   branch. Publish through the project's normal PR workflow.

An attachment upload publishes the file independently of Git commits. Upload
only the intended demo clip; avoid committing large raw videos or the `data/`
directory. See [GitHub's attachment documentation](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/attaching-files).
