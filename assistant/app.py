"""Streamlit chat page. Start it with: assistant web"""

from contextlib import closing
from pathlib import Path

import streamlit as st

from assistant import db, images, llm
from assistant.chat import Reply, cited
from assistant.ingest import Report, ingest, summarize
from assistant.picker import choose_files, choose_folder
from assistant.search import label


def show_answer_text(text):
    # Streamlit would otherwise render "$5 and $10" as a formula. Escaping "!" stops
    # images: instructions hidden in an email could use one to send data to a website.
    return text.replace("$", "\\$").replace("!", "\\!")


def show_sources(answer, sources):
    for number, source in cited(answer, sources):
        with st.expander(show_answer_text(f"[{number}] {label(source)}")):
            st.caption(source["path"])
            path = Path(source["path"])
            if path.suffix.lower() in images.SUFFIXES and path.exists():
                st.image(str(path))
            st.text(source["text"])


def fill_import_field(choose):
    try:
        with st.spinner("Waiting for your selection in the other window..."):
            chosen = choose()
        if chosen:
            st.session_state.import_paths = "\n".join(chosen)
    except (OSError, RuntimeError) as error:
        st.error(f"Could not open the window: {error}")


def run_import(conn, paths, prune, read_images):
    def progress(number, count, file, note):
        text = f"{number} of {count}: {file.name}" + (f" ({note})" if note else "")
        bar.progress(number / count, text=text)

    total = Report(pruned=prune)
    bar = st.progress(0.0)
    for path in paths:
        try:
            total.extend(
                ingest(
                    conn,
                    path,
                    prune=prune,
                    progress=progress,
                    read_images=read_images,
                )
            )
        except FileNotFoundError as error:
            st.error(str(error))
        except llm.ERRORS as error:
            st.error(f"Ollama error: {error}")
            break
    bar.empty()
    if paths:
        for line in summarize(total):
            st.text(line)


def sidebar(conn):
    with st.sidebar:
        if st.button("New chat", width="stretch"):
            st.session_state.conversation = None
        for row in db.list_conversations(conn):
            current = row["id"] == st.session_state.conversation
            if st.button(
                show_answer_text(row["title"]),
                key=f"conversation-{row['id']}",
                type="primary" if current else "tertiary",
            ):
                st.session_state.conversation = row["id"]
                st.rerun()

        st.divider()
        if st.button("Choose files...", icon=":material/description:", width="stretch"):
            fill_import_field(choose_files)
        if st.button("Choose folder...", icon=":material/folder_open:", width="stretch"):
            fill_import_field(choose_folder)
        with st.form("import"):
            st.text_area(
                "Files or folders to import, one per line",
                key="import_paths",
                placeholder=r"C:\path\to\documents",
            )
            read_images = st.checkbox(
                "Also read images",
                help="Reads images in folders and emails, at several seconds each. Photos without "
                "text are left out. Don't click elsewhere on the page until it finishes.",
            )
            prune = st.checkbox("Forget files deleted from the folder")
            submitted = st.form_submit_button("Import")
        if submitted:
            lines = st.session_state.import_paths.splitlines()
            paths = [p for line in lines if (p := line.strip().strip('"'))]
            run_import(conn, paths, prune, read_images)
        st.caption(f"{db.count_documents(conn)} documents")


def main():
    st.set_page_config(page_title="Personal assistant", page_icon="💬")
    st.session_state.setdefault("conversation", None)
    with closing(db.connect()) as conn:
        sidebar(conn)
        conversation = st.session_state.conversation
        messages = db.get_messages(conn, conversation) if conversation else []
        if not messages:
            st.title("Ask your documents")
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(show_answer_text(message["content"]))
                show_sources(message["content"], message["sources"])

        question = st.chat_input("Ask a question", disabled=not db.count_documents(conn))
        if not question:
            return
        with st.chat_message("user"):
            st.markdown(show_answer_text(question))
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching your documents..."):
                    reply = Reply(conn, conversation, question)
                st.write_stream(show_answer_text(part) for part in reply)
            except llm.ERRORS as error:
                st.error(f"Ollama error: {error}")
                return
        st.session_state.conversation = reply.conversation_id
    st.rerun()


main()
