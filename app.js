(() => {
  const {videos, images} = window.RESULTS;
  const createVideo = (item) => {
    const figure = document.createElement('figure');
    figure.id = `case-${item.id.toLowerCase()}`;
    figure.className = 'video-figure';
    figure.innerHTML = `
      <div class="video-frame">
        <video controls playsinline muted preload="none" poster="assets/${item.file}.jpg"
               aria-label="Case ${item.id}: pretreatment, real post-treatment and virtual post-treatment CT">
          <source src="assets/${item.file}.mp4" type="video/mp4">
          <a href="assets/${item.file}.mp4">Open the video</a>
        </video>
      </div>
      <figcaption class="video-caption">
        <strong>Case ${item.id}</strong>
        <span class="duration">${item.duration.toFixed(1)} s</span>
      </figcaption>`;
    return figure;
  };
  const collection = document.getElementById('video-results');
  videos.forEach(item => collection.append(createVideo(item)));

  const imageCollection = document.getElementById('image-results');
  images.forEach(item => {
    const figure = document.createElement('figure');
    figure.className = 'image-figure';
    figure.innerHTML = `
      <figcaption class="image-caption"><strong>Case ${item.id}</strong></figcaption>
      <div class="column-headings" aria-hidden="true">
        <div><span>Received treatment</span><small>Virtual CT</small></div>
        <div><span>Alternative treatment</span><small>Virtual CT</small></div>
        <div><span>Difference map</span><small>Between virtual CT images</small></div>
      </div>
      <div class="comparison-media">
        <img src="assets/${item.file}" width="${item.width}" height="${item.height}"
             loading="lazy" decoding="async"
             alt="Case ${item.id}. Left: virtual CT under the treatment received. Middle: virtual CT under the alternative regimen. Right: difference between the two virtual CT images.">
      </div>`;
    imageCollection.append(figure);
  });

  // Keep ordinary video playback simple and prevent several soundless sequences playing at once.
  const players = [...document.querySelectorAll('video')];
  players.forEach(player => player.addEventListener('play', () => {
    players.forEach(other => {if (other !== player) other.pause();});
  }));
})();
