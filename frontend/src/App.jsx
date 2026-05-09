import React, { useState } from "react";
import LandingPage from "./pages/LandingPage.jsx";
import RoadAnalysisPage from "./pages/RoadAnalysisPage.jsx";

export default function App() {
  const [page, setPage] = useState("landing");
  const [selectedRoad, setSelectedRoad] = useState(null);

  function openRoadAnalysis(road) {
    setSelectedRoad(road);
    setPage("analysis");
  }

  function backToLanding() {
    setPage("landing");
  }

  if (page === "analysis" && selectedRoad) {
    return <RoadAnalysisPage road={selectedRoad} onBack={backToLanding} />;
  }

  return <LandingPage onOpenRoad={openRoadAnalysis} />;
}