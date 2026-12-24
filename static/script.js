// Green floating particles animation for EcoOps landing page
const canvas = document.getElementById("stars");
const ctx = canvas.getContext("2d");

let particles = [];
const numParticles = 160;

function resizeCanvas() {
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
}
resizeCanvas();
window.addEventListener("resize", resizeCanvas);

function createParticles() {
  particles = [];
  for (let i = 0; i < numParticles; i++) {
    particles.push({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height,
      size: Math.random() * 1.8 + 0.3,
      speed: Math.random() * 0.4 + 0.15,
      // Mostly green tones with occasional white
      color: Math.random() > 0.25
        ? `rgba(0, ${Math.floor(180 + Math.random() * 75)}, ${Math.floor(80 + Math.random() * 60)}, ${(Math.random() * 0.5 + 0.4).toFixed(2)})`
        : `rgba(255, 255, 255, ${(Math.random() * 0.3 + 0.2).toFixed(2)})`,
    });
  }
}

function drawParticles() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  particles.forEach((p) => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
    ctx.fillStyle = p.color;
    ctx.fill();
  });
}

function moveParticles() {
  particles.forEach((p) => {
    p.y += p.speed;
    if (p.y > canvas.height) {
      p.y = 0;
      p.x = Math.random() * canvas.width;
    }
  });
}

function animate() {
  drawParticles();
  moveParticles();
  requestAnimationFrame(animate);
}

createParticles();
animate();
