"""Launch the local evidence workspace. Saved results are free of model calls."""

import argparse
from html import escape
import os

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')

from scripts.retrieval_demo import DemoService, ModalSearch, ROOT


def build_demo(service):
    import gradio as gr

    choices = [('EVIE · saved results', 'evie'), ('EVIE + Qwen 8B · saved results', 'evie-qwen')]
    if service.live_search is not None:
        choices.append(('EVIE · live GPU search', 'live'))
    examples = [(f'Q{qid} · {question[:92]}{"…" if len(question) > 92 else ""}', str(qid))
                for qid, question in sorted(service.queries.items())]
    initial_id = '0' if 0 in service.queries else (examples[0][1] if examples else None)
    initial_question = service.queries.get(int(initial_id), '') if initial_id is not None else ''

    def detail(row):
        number = row.get('page_number_in_doc')
        viewer = str(number + 1) if number is not None else 'unavailable'
        return (f"**{escape(row.get('file_name', 'Document mapping unavailable'))}**  \n"
            f"PDF viewer page **{viewer}** · corpus_id **{row['corpus_id']}**  \n"
            'Viewer page numbers start at 1; the dataset page index starts at 0.')

    def present(result):
        rows = result['rows']
        gallery_rows = [r for r in rows if r['image_path']]
        gallery = [(r['image_path'], f"#{r['rank']:02d} · corpus {r['corpus_id']} · page {r['page_number_in_doc'] + 1}")
                   for r in gallery_rows]
        table = [[r['rank'], r['corpus_id'], r.get('file_name', 'Mapping unavailable'),
            r['page_number_in_doc'] + 1 if r.get('page_number_in_doc') is not None else '—',
            f"{r['score']:.3f}" if 'score' in r else '—'] for r in rows]
        timing = result['timings']
        if result['live']:
            note = (f"Query encoding **{timing['encoding_seconds']:.2f}s** · "
                f"MaxSim **{timing['search_seconds']:.2f}s** · "
                f"Request + previews **{result['wall_seconds']:.2f}s**. "
                'Modal GPU usage is billed; the first request can include a cold start.')
        else:
            note = ('**Saved ranking replay.** No fresh search, GPU, model API or answer generation. '
                f"Local loading + previews: {result['wall_seconds']:.2f}s. "
                'Similarity scores were not published, so the score column is blank.')
        if result['missing_images']:
            note += f" **{result['missing_images']} previews unavailable:** download the local PDFs and page metadata."
        cards = ('<div class="result-summary">'
            f'<div><span>RESULTS</span><strong>{len(rows):02d}</strong></div>'
            f'<div><span>DOCUMENTS</span><strong>{len({r.get("file_name") for r in rows if r.get("file_name")}):02d}</strong></div>'
            f'<div class="source-card"><span>RETRIEVAL</span><strong>{escape(result["source"])}</strong></div></div>')
        first = gallery_rows[0] if gallery_rows else None
        return cards, gallery, table, first['image_path'] if first else None, detail(first) if first else '', note, gallery_rows

    empty = ('<div class="empty-summary">Choose a question and find its evidence.</div>',
             [], [], None, '', ('Choose your settings, then select Find evidence. No new request has been run.'
                 if service.queries else 'Download dataset metadata to browse saved questions. No models are called.'), [])
    welcome = [{'role': 'assistant', 'content': (
        "Ask a question and explore the supporting document pages. "
        "Choose an example below, then press **Send**. "
        "This demo retrieves evidence; it does not generate answers.")}]

    def search(question, method, top_k, query_id, history, turns):
        messages = list(history or welcome)
        previous = list(turns or [])
        text = question.strip() if isinstance(question, str) else ''
        if not text:
            raise gr.Error('Enter a question first.')
        messages.extend([{'role': 'user', 'content': text}, {'role': 'assistant', 'content':
            'Searching the full corpus…' if method == 'live' else 'Loading saved retrieval results…'}])
        selector = gr.Dropdown(choices=[(f"Search {i + 1} · {t['question'][:58]}", str(i))
            for i, t in enumerate(previous)], value=None, interactive=bool(previous))
        yield (*empty, messages, previous, selector, text)
        try:
            result = service.run(text, method, int(top_k), query_id)
            rows = result['rows']
            documents = len({r.get('file_name') for r in rows if r.get('file_name')})
            source = 'Live EVIE search' if result['live'] else result['source'] + ' · saved replay'
            messages[-1] = {'role': 'assistant', 'content': (
                f"Found **{len(rows)} candidate pages** across **{documents} documents**.\n\n"
                f"**{source}.** Open a thumbnail in the evidence panel to inspect the source. "
                "These are retrieval candidates, not a generated answer or a guarantee of relevance.")}
            previous.append({'question': text, 'result': result, 'message_index': len(messages) - 1})
            selector = gr.Dropdown(choices=[(f"Search {i + 1} · {t['question'][:58]}", str(i))
                for i, t in enumerate(previous)], value=str(len(previous) - 1), interactive=True)
            yield (*present(result), messages, previous, selector, '')
        except (ValueError, FileNotFoundError) as exc:
            messages[-1] = {'role': 'assistant', 'content': str(exc)}
            yield (*empty, messages, previous, selector, text)

    def revisit(turns, selected):
        if selected is None:
            return tuple(gr.skip() for _ in empty)
        index = int(selected)
        if not 0 <= index < len(turns):
            return tuple(gr.skip() for _ in empty)
        return present(turns[index]['result'])

    def revisit_message(turns, event: gr.SelectData):
        index = event.index[0] if isinstance(event.index, (tuple, list)) else event.index
        for i, turn in enumerate(turns):
            if index in (turn['message_index'] - 1, turn['message_index']):
                return str(i)
        return gr.skip()

    def select_page(rows, event: gr.SelectData):
        row = rows[int(event.index)]
        return row['image_path'], detail(row)

    def mode_note(method):
        if method == 'live':
            return 'Live search encodes your new question on a Modal GPU. Charges apply; a cold start may take a minute or more.'
        return 'Local replay · no model calls. Choose a saved question; edited questions require live search.'

    example_buttons = []
    with gr.Blocks(title='Evidence · Visual document retrieval', analytics_enabled=False) as demo:
        gr.HTML('<header class="masthead"><div class="brand"><span class="brand-mark">E</span>'
            '<span>EVIDENCE<span class="brand-sub">MULTIMODAL RETRIEVAL</span></span></div>'
            '<span class="local-pill">LOCAL WORKSPACE</span></header>'
            '<section class="hero"><div><p class="eyebrow">VIDORE V3 / INDUSTRIAL</p>'
            '<h1>Ask a question.<br><span>Inspect the evidence.</span></h1>'
            '<p class="hero-copy">Explore visual search across technical manuals, tables and diagrams.</p></div>'
            '<div class="corpus-label"><strong>5,244</strong><span>pages · 27 documents<br>English benchmark queries</span></div></section>')
        gallery_state = gr.State([])
        turns = gr.State([])
        with gr.Row(elem_id='workspace', equal_height=False):
            with gr.Column(scale=6, min_width=350, elem_id='query-panel'):
                gr.HTML('<div class="panel-heading"><span class="section-no">01</span><h2>Conversation</h2>'
                    '<span class="heading-note">Ask · retrieve · inspect</span></div>')
                chat = gr.Chatbot(value=welcome, height=300, show_label=False, layout='bubble',
                    buttons=['copy'], feedback_options=[], allow_tags=False,
                    elem_id='conversation', min_height=260)
                gr.Markdown('**Try a question**', elem_id='example-label')
                with gr.Row(elem_id='example-chips'):
                    for qid, label in [(0, 'Emergency shutdown'), (6, 'Revision markings'), (158, 'Refueling distance')]:
                        if qid in service.queries:
                            chip = gr.Button(label, size='sm', min_width=90)
                            example_buttons.append((qid, chip))
                question = gr.Textbox(value=initial_question, label='Message', lines=3, max_lines=5,
                    placeholder='Ask about a component, a procedure, or a diagram…', max_length=2000)
                with gr.Row():
                    clear = gr.Button('New chat', size='lg', scale=1)
                    run = gr.Button('Send  →', variant='primary', size='lg', elem_id='search-button', scale=2)
                with gr.Accordion('Examples & retrieval settings', open=False):
                    query_id = gr.Dropdown(examples, value=initial_id, label='Benchmark question',
                        filterable=True, interactive=bool(examples))
                    use_example = gr.Button('Use selected example', size='sm')
                    method = gr.Dropdown(choices, value='evie', label='Retrieval mode')
                    top_k = gr.Slider(1, 10, value=10, step=1, label='Evidence pages')
                cost = gr.Markdown(mode_note('evie'), elem_id='mode-note')
                if service.live_search is None:
                    gr.Markdown('**Saved demo · no GPU calls.** Live search is off.', elem_id='live-disabled')
                gr.HTML('<div class="scope-note">Each message is an independent search. '
                    'Click a past message to revisit its evidence.</div>')
            with gr.Column(scale=7, min_width=400, elem_id='evidence-panel'):
                gr.HTML('<div class="panel-heading"><span class="section-no">02</span><h2>Evidence pages</h2>'
                    '<span class="heading-note">Select a thumbnail to inspect</span></div>')
                selected_turn = gr.Dropdown(choices=[], value=None, label='Evidence from conversation',
                    interactive=False)
                status = gr.HTML(empty[0])
                with gr.Tabs():
                    with gr.Tab('Page gallery'):
                        gallery = gr.Gallery([], columns=5, rows=2, height=310,
                            object_fit='contain', allow_preview=False, interactive=False,
                            show_label=False, buttons=[], elem_id='page-gallery')
                    with gr.Tab('Ranking details'):
                        table = gr.Dataframe([], headers=['Rank', 'Corpus ID', 'Document', 'PDF page', 'Score'],
                            datatype=['number', 'number', 'str', 'str', 'str'], type='array',
                            interactive=False, wrap=True, show_label=False, max_height=310)
                timing = gr.Markdown('Send a message to retrieve evidence. No answer generation is enabled.', elem_id='timing-note')
                with gr.Accordion('Page inspector', open=True):
                    metadata = gr.Markdown('', elem_id='page-metadata')
                    preview = gr.Image(None, height=480, interactive=False, show_label=False,
                        type='filepath', buttons=['fullscreen'], elem_id='page-inspector')
        gr.HTML('<footer class="footer">MULTIMODAL RETRIEVAL BENCHMARK<span>EVIE-4.5B · ViDoRe v3 Industrial</span></footer>')
        outputs = [status, gallery, table, preview, metadata, timing, gallery_state]
        chat_outputs = [*outputs, chat, turns, selected_turn, question]
        search_inputs = [question, method, top_k, query_id, chat, turns]
        run.click(search, search_inputs, chat_outputs,
            concurrency_limit=1, concurrency_id='retrieval', api_name='retrieve')
        question.submit(search, search_inputs, chat_outputs,
            concurrency_limit=1, concurrency_id='retrieval', api_visibility='private')
        query_id.change(lambda qid: service.queries[int(qid)], query_id, question, api_visibility='private')
        use_example.click(lambda qid: service.queries[int(qid)], query_id, question, api_visibility='private')
        # Bind chips after both their target components exist.
        for qid, chip in example_buttons:
            chip.click(lambda qid=qid: (service.queries[qid], str(qid)),
                outputs=[question, query_id], api_visibility='private')
        method.change(mode_note, method, cost, api_visibility='private')
        selected_turn.change(revisit, [turns, selected_turn], outputs, api_visibility='private')
        chat.select(revisit_message, turns, selected_turn, api_visibility='private')
        gallery.select(select_page, gallery_state, [preview, metadata], api_visibility='private')
        def reset():
            return (*empty, welcome, [], gr.Dropdown(choices=[], value=None, interactive=False), initial_question)

        clear.click(reset, outputs=chat_outputs, concurrency_id='retrieval', api_visibility='private')
        chat.clear(reset, outputs=chat_outputs, concurrency_id='retrieval', api_visibility='private')
    return demo.queue(max_size=8, default_concurrency_limit=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-live', action='store_true', help='Opt in to billed Modal GPU search; disabled by default')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    live = ModalSearch() if args.enable_live else None
    try:
        demo = build_demo(DemoService(live_search=live))
        demo.launch(server_name='127.0.0.1', server_port=args.port, share=False,
            theme=gradio_theme(), css=(ROOT / 'assets/gradio_demo.css').read_text(),
            allowed_paths=[str(ROOT / 'data/demo_cache/pages')], footer_links=[],
            show_error=False)
    finally:
        if live is not None:
            live.close()


def gradio_theme():
    import gradio as gr
    return gr.themes.Soft(primary_hue='emerald', neutral_hue='slate',
        font=['ui-sans-serif', 'system-ui', 'sans-serif'])


if __name__ == '__main__':
    main()
