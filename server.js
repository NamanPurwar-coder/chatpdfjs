import express from "express";
import dotenv from "dotenv";
import multer from "multer";
import path from "node:path";
import crypto from "node:crypto";
import { mkdir, unlink } from "node:fs/promises";

// PDF loader
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";

// Text splitter
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

// Google AI models
import {
  GoogleGenerativeAIEmbeddings,
  ChatGoogleGenerativeAI,
} from "@langchain/google-genai";

// Vector store
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";

// Load environment variables
dotenv.config();

// Create Express application
const app = express();

// Allow Express to read JSON request bodies
app.use(express.json());

// Serve HTML, CSS and JS from public folder
app.use(express.static("public"));

// Make sure the temporary upload folder exists
await mkdir("uploads", { recursive: true });

// Initialize Google embeddings
// Documents and queries must use different task types for good retrieval:
// RETRIEVAL_DOCUMENT for the PDF chunks, RETRIEVAL_QUERY for the question.
class DocumentEmbeddings extends GoogleGenerativeAIEmbeddings {

  constructor(fields) {
    super({ ...fields, taskType: "RETRIEVAL_DOCUMENT" });

    this.queryEmbeddings = new GoogleGenerativeAIEmbeddings({
      ...fields,
      taskType: "RETRIEVAL_QUERY",
    });
  }

  embedQuery(question) {
    return this.queryEmbeddings.embedQuery(question);
  }

}

const embeddings = new DocumentEmbeddings({
  model: "gemini-embedding-001",
});

// Initialize Gemini LLM
const llm = new ChatGoogleGenerativeAI({
  model: "gemini-3.5-flash-lite",
  temperature: 0.2,
});

// Store the vector database for the currently uploaded PDF
let vectorStore = null;
let currentDocument = null;

// Configure PDF uploads
const upload = multer({
  storage: multer.diskStorage({
    destination: "uploads/",
    filename: (req, file, cb) => {
      cb(null, `${Date.now()}-${crypto.randomUUID()}.pdf`);
    },
  }),
  limits: {
    fileSize: 20 * 1024 * 1024, // 20 MB
  },
  fileFilter: (req, file, cb) => {
    const isPDF =
      file.mimetype === "application/pdf" ||
      path.extname(file.originalname).toLowerCase() === ".pdf";

    if (isPDF) {
      cb(null, true);
    } else {
      cb(new Error("Only PDF files are allowed"));
    }
  },
});

// Load a PDF, split it, and build an in-memory vector store
async function buildVectorStore(filePath) {

  // 1. Load PDF
  const loader = new PDFLoader(filePath);

  const docs = await loader.load();

  // 2. Check that the PDF contains readable text
  const hasText = docs.some((doc) => doc.pageContent.trim().length > 0);

  if (!hasText) {
    throw new Error("No readable text found in this PDF");
  }

  // 3. Split documents
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });

  const splitDocs = await splitter.splitDocuments(docs);

  // 4. Create embeddings and vector store
  const store = await MemoryVectorStore.fromDocuments(
    splitDocs,
    embeddings
  );

  return {
    store,
    pages: docs.length,
    chunks: splitDocs.length,
  };
}

// API to upload a PDF
app.post("/upload", upload.single("pdf"), async (req, res) => {

  if (!req.file) {
    return res.status(400).json({
      error: "Please upload a PDF file",
    });
  }

  try {

    console.log(`Processing PDF: ${req.file.originalname}`);

    const { store, pages, chunks } = await buildVectorStore(req.file.path);

    vectorStore = store;

    currentDocument = {
      name: req.file.originalname,
      pages,
      chunks,
    };

    console.log(
      `PDF processed successfully: ${pages} page(s), ${chunks} chunk(s)`
    );

    res.json({
      message: "PDF processed successfully",
      document: currentDocument,
    });

  } catch (error) {

    console.error("PDF processing failed:", error);

    res.status(400).json({
      error: "Could not process this PDF. Make sure it contains readable text.",
    });

  } finally {

    // Remove the temporary upload after processing
    await unlink(req.file.path).catch(() => {});

  }

});

// API to ask questions about the uploaded PDF
app.post("/ask", async (req, res) => {

  try {

    // Get question from frontend
    const { question } = req.body;

    // Check if question is empty
    if (!question) {
      return res.status(400).json({
        error: "Please enter a question",
      });
    }

    // Check if a PDF has been uploaded
    if (!vectorStore) {
      return res.status(400).json({
        error: "Please upload a PDF first",
      });
    }

    // 5. Similarity search
    const documents = await vectorStore.similaritySearch(
      question,
      3
    );

    // Create context from retrieved documents
    const context = documents
      .map((doc) => doc.pageContent)
      .join("\n\n");

    // Create prompt
    const prompt = `
      Answer the question using only the given context.

      If the answer is not in the context, say that you could not find it in the PDF.

      Context:
      ${context}

      Question:
      ${question}
    `;

    // Generate answer using Gemini
    const answer = await llm.invoke(prompt);

    // Send answer to frontend
    res.json({
      answer: answer.content,
    });

  } catch (error) {

    console.error(error);

    res.status(500).json({
      error: "Something went wrong",
    });

  }

});

// Handle upload and server errors with clear messages
app.use((error, req, res, next) => {

  if (error instanceof multer.MulterError) {

    if (error.code === "LIMIT_FILE_SIZE") {
      return res.status(400).json({
        error: "PDF is too large. Maximum size is 20 MB.",
      });
    }

    return res.status(400).json({
      error: error.message,
    });

  }

  if (error.message === "Only PDF files are allowed") {
    return res.status(400).json({
      error: error.message,
    });
  }

  console.error(error);

  res.status(500).json({
    error: "Something went wrong",
  });

});

// Start server
function startServer() {

  const port = process.env.PORT || 3000;

  const server = app.listen(port, () => {
    console.log(`Server running on http://localhost:${port}`);
  });

  // Give a clear message instead of crashing silently
  server.on("error", (error) => {

    if (error.code === "EADDRINUSE") {
      console.error(
        `Port ${port} is already in use. Stop the other process or set a different PORT in .env`
      );
    } else {
      console.error("Server error:", error);
    }

    process.exit(1);
  });

}

startServer();
