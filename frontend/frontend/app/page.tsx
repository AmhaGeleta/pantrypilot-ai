
"use client";

import { useEffect, useState } from "react";
import { apiGet } from "@/lib/api";

interface HealthResponse {
  status: string;
  application: string;
}

export default function Home() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function checkBackend() {
      try {
        const data = await apiGet<HealthResponse>("/health");
        setHealth(data);
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Unable to connect to backend"
        );
      } finally {
        setLoading(false);
      }
    }

    checkBackend();
  }, []);

  return (
    <main className="min-h-screen p-8">
      <h1 className="text-3xl font-bold">PantryPilot AI</h1>
      <p className="mt-2 text-gray-600">
        AI-powered meal planning and grocery optimization.
      </p>

      <section className="mt-8 rounded-lg border p-6">
        <h2 className="text-xl font-semibold">Backend Connection</h2>

        {loading && <p className="mt-3">Checking backend...</p>}

        {health && (
          <div className="mt-3">
            <p className="text-green-700">Backend connected successfully.</p>
            <p>Status: {health.status}</p>
            <p>Application: {health.application}</p>
          </div>
        )}

        {error && (
          <p className="mt-3 text-red-600">
            Backend connection failed: {error}
          </p>
        )}
      </section>
    </main>
  );
}
