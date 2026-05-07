import "./App.css";
import { useState } from "react";
import ExperimentSetup from "./components/ExperimentSetup";
import ExperimentRunner from "./components/ExperimentRunner";

function App() {
  const [config, setConfig] = useState(null);

  return (
    <>
      {!config ? (
        <ExperimentSetup onStart={(c) => setConfig(c)} />
      ) : (
        <ExperimentRunner
          fileData={config.fileData}
          duration={config.duration}
          onBack={() => setConfig(null)}
        />
      )}
    </>
  );
}

export default App;
