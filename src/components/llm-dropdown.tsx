"use client";

import React, { useState } from "react";
import { Label } from "~/components/ui/label";
import { Input } from "~/components/ui/input";
import { Button } from "~/components/ui/button";

interface LlmDropdownProps {
  service: "openai" | "ollama" | "google";
  onServiceChange: (service: "openai" | "ollama" | "google") => void;
  model: string;
  onModelChange: (model: string) => void;
  isOpen: boolean;
}

export function LlmDropdown({
  service,
  onServiceChange,
  model,
  onModelChange,
  isOpen,
}: LlmDropdownProps) {
  if (!isOpen) return null;

  return (
    <div className="rounded-md border-2 border-black bg-purple-200 p-4">
      <div className="space-y-4">
        <div>
          <Label htmlFor="llm-service" className="font-bold text-black">
            LLM Provider
          </Label>
          <div className="mt-2 flex space-x-2">
            <Button
              onClick={() => onServiceChange("openai")}
              variant={service === "openai" ? "default" : "outline"}
              className={`border-2 border-black ${
                service === "openai"
                  ? "bg-purple-500 text-white"
                  : "bg-purple-300 hover:bg-purple-400"
              }`}
            >
              OpenAI
            </Button>
            <Button
              onClick={() => onServiceChange("ollama")}
              variant={service === "ollama" ? "default" : "outline"}
              className={`border-2 border-black ${
                service === "ollama"
                  ? "bg-purple-500 text-white"
                  : "bg-purple-300 hover:bg-purple-400"
              }`}
            >
              Ollama
            </Button>
            <Button
              onClick={() => onServiceChange("google")}
              variant={service === "google" ? "default" : "outline"}
              className={`border-2 border-black ${
                service === "google"
                  ? "bg-purple-500 text-white"
                  : "bg-purple-300 hover:bg-purple-400"
              }`}
            >
              Google
            </Button>
          </div>
        </div>

        {service === "ollama" && (
          <div>
            <Label htmlFor="ollama-model" className="font-bold text-black">
              Ollama Model Name
            </Label>
            <Input
              id="ollama-model"
              value={model}
              onChange={(e) => onModelChange(e.target.value)}
              placeholder="e.g., llama3"
              className="mt-2 border-2 border-black"
            />
          </div>
        )}
      </div>
    </div>
  );
}
