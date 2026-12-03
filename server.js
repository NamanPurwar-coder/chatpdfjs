
import express from "express";
import dotenv from "dotenv";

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

// Initialize Google embeddings
// Documents and queries must use different task types for good retrieval:
// RETRIEVAL_DOCUMENT for the PDF chunks, RETRIEVAL_QUERY for the question.
class ResumeEmbeddings extends GoogleGenerativeAIEmbeddings {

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

const embeddings = new ResumeEmbeddings({
  model: "gemini-embedding-001",
});

// Initialize Gemini LLM
const llm = new ChatGoogleGenerativeAI({
  model: "gemini-3.5-flash-lite",
  temperature: 0.2,
});

// Store vector database
let vectorStore;

// Function to initialize RAG
async function initializeRAG() {

  // 1. Load PDF
  const loader = new PDFLoader("./NamanPurwarResume.pdf");

  const docs = await loader.load();

  console.log("PDF loaded successfully");

  // 2. Split documents
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });

  const splitDocs = await splitter.splitDocuments(docs);

  console.log("Documents split successfully");

  // 3. Create embeddings and vector store
  vectorStore = await MemoryVectorStore.fromDocuments(
    splitDocs,
    embeddings
  );

  console.log("Vector store created successfully");
}

// API to ask questions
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

    // 4. Similarity search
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

// Start server after initializing RAG
async function startServer() {

  try {

    await initializeRAG();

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

  } catch (error) {

    console.error("RAG initialization failed:", error);
    process.exit(1);

  }

}

startServer();
