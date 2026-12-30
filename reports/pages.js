function enableDownload(data) {
  const link = document.getElementById("plot-download");
  link.onclick = () => {
    const blob = new Blob([JSON.stringify(data)], {type: "application/json"});
    const url = URL.createObjectURL(blob);
    link.href = url;
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  };
  link.hidden = false;
}

// Only the data comes from the remote copy. Run the plot code bundled with this page.
async function loadReport(source, draw) {
  const status = document.getElementById("plot-status");
  try {
    const response = await fetch(source);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    let data;
    if (source.endsWith(".gzdata")) {
      const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
      data = await new Response(stream).json();
    } else {
      const html = await response.text();
      const marker = "<script>const DATA=";
      const start = html.indexOf(marker);
      const end = html.indexOf(";\n", start);
      if (start < 0 || end < 0) throw new Error("Missing report data");
      data = JSON.parse(html.slice(start + marker.length, end));
    }
    enableDownload(data);
    draw(data);
    status.remove();
  } catch (error) {
    console.error(error);
    status.textContent = "The interactive plots could not load. ";
    const retry = document.createElement("button");
    retry.textContent = "Try again";
    retry.onclick = () => location.reload();
    status.append(retry);
  }
}
