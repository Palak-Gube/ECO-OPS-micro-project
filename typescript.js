import React, { useState } from "react";
import { motion } from "framer-motion";
import { Card, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from "recharts";

export default function EcoOpsApp() {
  const [page, setPage] = useState("home");
  const [loading, setLoading] = useState(false);
  
  // This state will hold the real data from your Python backend
  const [sampleResults, setSampleResults] = useState([
    { model: "XGBoost", value: 0 },
    { model: "Random Forest", value: 0 },
    { model: "Ridge", value: 0 },
  ]);

  const [form, setForm] = useState({
    name: "",
    borough: "",
    type: "",
    area: "",
    year: "",
  });

  const handleChange = (field, value) => {
    setForm({ ...form, [field]: value });
  };

  // --- NEW INTEGRATION FUNCTION ---
  // This function talks to your Flask app.py
  const handleAnalyze = async () => {
    setLoading(true);
    try {
      const response = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form), 
      });

      if (!response.ok) throw new Error("Backend response error");

      const data = await response.json();
      
      // Update our chart data with real results from Python
      setSampleResults(data); 
      setPage("analysis");
    } catch (err) {
      alert("Backend Error: Make sure your Python app.py is running!");
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  // --- HOME PAGE ---
  if (page === "home") {
    return (
      <div className="h-screen bg-black text-white flex flex-col items-center justify-center">
        <motion.h1
          initial={{ opacity: 0, y: 50 }}
          animate={{ opacity: 1, y: 0 }}
          className="text-5xl font-bold mb-6"
        >
          EcoOps Analytics
        </motion.h1>
        <p className="text-lg mb-8 text-gray-400">
          Sustainable Building Intelligence Platform
        </p>
        <Button onClick={() => setPage("form")}>Get Started</Button>
      </div>
    );
  }

  // --- FORM PAGE ---
  if (page === "form") {
    return (
      <div className="min-h-screen bg-black text-white flex items-center justify-center">
        <Card className="w-full max-w-xl p-6 bg-zinc-900 border-zinc-800">
          <CardContent className="space-y-4">
            <h2 className="text-2xl font-bold">Building Details</h2>

            <Input
              placeholder="Building Name"
              className="bg-black border-zinc-700"
              onChange={(e) => handleChange("name", e.target.value)}
            />

            <Select onValueChange={(val) => handleChange("borough", val)}>
              <SelectTrigger className="bg-black border-zinc-700">
                <SelectValue placeholder="Select Borough" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="Manhattan">Manhattan</SelectItem>
                <SelectItem value="Brooklyn">Brooklyn</SelectItem>
                <SelectItem value="Queens">Queens</SelectItem>
                <SelectItem value="Bronx">Bronx</SelectItem>
                <SelectItem value="Staten Island">Staten Island</SelectItem>
              </SelectContent>
            </Select>

            <Select onValueChange={(val) => handleChange("type", val)}>
              <SelectTrigger className="bg-black border-zinc-700">
                <SelectValue placeholder="Property Type" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="Office">Office</SelectItem>
                <SelectItem value="Multifamily Housing">Multifamily Housing</SelectItem>
                <SelectItem value="Hotel">Hotel</SelectItem>
                <SelectItem value="Retail Store">Retail</SelectItem>
              </SelectContent>
            </Select>

            <Input
              type="number"
              placeholder="Total Square Footage"
              className="bg-black border-zinc-700"
              onChange={(e) => handleChange("area", e.target.value)}
            />

            <Input
              type="number"
              placeholder="Year Built"
              className="bg-black border-zinc-700"
              onChange={(e) => handleChange("year", e.target.value)}
            />

            {/* Changed onClick to handleAnalyze */}
            <Button 
              className="w-full bg-green-600 hover:bg-green-700" 
              onClick={handleAnalyze}
              disabled={loading}
            >
              {loading ? "Calculating..." : "Analyze"}
            </Button>
          </CardContent>
        </Card>
      </div>
    );
  }

  // --- ANALYSIS PAGE ---
  if (page === "analysis") {
    return (
      <div className="min-h-screen bg-black text-white p-10">
        <div className="flex justify-between items-center mb-6">
          <h1 className="text-3xl font-bold">Analysis Report: {form.name}</h1>
          <Button variant="outline" onClick={() => setPage("form")}>New Entry</Button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-10">
          {sampleResults.map((item) => (
            <Card key={item.model} className="bg-zinc-900 border-zinc-800">
              <CardContent className="p-6">
                <h2 className="text-xl font-semibold text-gray-400">{item.model}</h2>
                <p className="text-4xl font-bold mt-2">{item.value}</p>
                <p className="text-xs text-gray-500 mt-1">kBtu/ft² Predicted</p>
              </CardContent>
            </Card>
          ))}
        </div>

        <div className="h-80 bg-zinc-900 p-6 rounded-2xl border border-zinc-800">
          <h3 className="text-lg font-medium mb-4 text-zinc-400">Efficiency Accuracy Check</h3>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={sampleResults}>
              <XAxis dataKey="model" stroke="#52525b" />
              <YAxis stroke="#52525b" />
              <Tooltip 
                contentStyle={{ backgroundColor: "#18181b", border: "none" }}
                itemStyle={{ color: "#fff" }}
              />
              <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                {sampleResults.map((entry, index) => (
                   // Set colors to differentiate the models visually
                  <Cell key={`cell-${index}`} fill={index === 2 ? "#22c55e" : "#3b82f6"} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    );
  }
}