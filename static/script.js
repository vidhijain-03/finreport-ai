"use strict";

const $ = id => document.getElementById(id);

const documentSelect = $("document");


// Display status messages
function status(id, text, error = false) {

    const element = $(id);

    element.textContent = text;

    element.classList.toggle("error", error);
}


// Common API request function
async function api(url, options) {

    const response = await fetch(url, options);

    let data;

    try {

        data = await response.json();

    } catch {

        throw new Error(
            `Server returned HTTP ${response.status}`
        );
    }

    if (!response.ok) {

        throw new Error(
            typeof data.detail === "string"
                ? data.detail
                : `Request failed (${response.status})`
        );
    }

    return data;
}


// Fetch all indexed documents
async function refresh(selected = documentSelect.value) {

    const data = await api("/documents");

    documentSelect.replaceChildren(
        new Option("Select a report", "")
    );

    for (const doc of data.documents) {

        documentSelect.add(
            new Option(
                `${doc.file_name} (${doc.chunks} chunks)`,
                doc.document_id
            )
        );
    }

    if (
        [...documentSelect.options].some(
            option => option.value === selected
        )
    ) {

        documentSelect.value = selected;
    }
}


// Clear previous answer
function clearAnswer() {

    $("answer-area").hidden = true;

    $("empty").hidden = false;

    $("answer-text").textContent = "";

    $("citations").replaceChildren();

    status("answer-status", "");
}


// Display generated answer and citations
function displayAnswer(data) {

    $("answer-area").hidden = false;

    $("empty").hidden = true;

    $("answer-text").textContent = data.answer;

    $("answer-tag").textContent = data.information_found
        ? "Source citations available"
        : "Information not found";

    $("citations").replaceChildren();

    const citations = data.citations || [];

    $("citation-area").hidden = !citations.length;

    $("citation-count").textContent =
        `(${citations.length})`;

    for (const citation of citations) {

        const card = document.createElement("details");

        const title = document.createElement("summary");

        title.textContent =
            `[${citation.number}] PDF page ` +
            `${citation.page_number} · ${citation.file_name}`;

        const excerpt = document.createElement("pre");

        excerpt.textContent = citation.excerpt;

        card.append(title, excerpt);

        $("citations").append(card);
    }
}


// Display selected PDF filename
$("pdf").addEventListener("change", () => {

    $("file-name").textContent =
        $("pdf").files[0]?.name || "";
});


// Refresh available documents
$("refresh").addEventListener("click", async () => {

    try {

        await refresh();

        status(
            "upload-status",
            "Reports refreshed."
        );

    } catch (error) {

        status(
            "upload-status",
            error.message,
            true
        );
    }
});


// Clear answer when document changes
documentSelect.addEventListener(
    "change",
    clearAnswer
);


// Upload PDF and execute ingestion pipeline
$("upload-form").addEventListener(
    "submit",
    async event => {

        event.preventDefault();

        const file = $("pdf").files[0];

        if (!file) {
            return;
        }

        const formData = new FormData();

        formData.append("file", file);

        // Disable buttons during ingestion
        $("upload-btn").disabled = true;
        $("ask-btn").disabled = true;
        $("refresh").disabled = true;
        documentSelect.disabled = true;

        status(
            "upload-status",
            "Extracting and indexing report. Keep this page open."
        );

        try {

            // Call FastAPI upload endpoint
            const data = await api("/upload", {

                method: "POST",

                body: formData
            });

            // Refresh and select newly indexed report
            await refresh(data.data.document_id);

            clearAnswer();

            status(
                "upload-status",
                `Indexed ${data.data.chunks} chunks successfully.`
            );

        } catch (error) {

            status(
                "upload-status",
                error.message,
                true
            );

        } finally {

            $("upload-btn").disabled = false;
            $("ask-btn").disabled = false;
            $("refresh").disabled = false;
            documentSelect.disabled = false;
        }
    }
);


// Submit question and generate answer
$("question-form").addEventListener(
    "submit",
    async event => {

        event.preventDefault();

        const query = $("question").value.trim();

        const document_id = documentSelect.value;

        // Validate input
        if (!document_id || !query) {

            status(
                "answer-status",
                "Select a report and enter a question.",
                true
            );

            return;
        }

        clearAnswer();

        // Disable buttons during answer generation
        $("ask-btn").disabled = true;
        $("upload-btn").disabled = true;
        $("refresh").disabled = true;
        documentSelect.disabled = true;

        status(
            "answer-status",
            "Retrieving evidence and generating answer..."
        );

        try {

            // Call FastAPI answer endpoint
            const data = await api("/answer", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    query,
                    document_id
                })
            });

            // Display answer and source citations
            displayAnswer(data);

            status("answer-status", "");

        } catch (error) {

            status(
                "answer-status",
                error.message,
                true
            );

        } finally {

            $("ask-btn").disabled = false;
            $("upload-btn").disabled = false;
            $("refresh").disabled = false;
            documentSelect.disabled = false;
        }
    }
);


// Fetch application configuration
api("/info")
    .then(info => {

        $("file-limit").textContent =
            `· ${info.max_upload_mb} MB max`;
    })
    .catch(() => {});


// Load indexed reports when page opens
refresh().catch(error => {

    status(
        "upload-status",
        error.message,
        true
    );
});