const drop=document.getElementById('drop'),input=document.getElementById('image');
if(drop){
  const show=f=>{if(!f)return;const r=new FileReader();r.onload=e=>{const p=document.getElementById('preview');p.src=e.target.result;p.classList.remove('d-none');document.getElementById('go').disabled=false};r.readAsDataURL(f)};
  drop.addEventListener('click',()=>input.click());
  drop.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();input.click()}});
  ['dragover','dragenter'].forEach(t=>drop.addEventListener(t,e=>{e.preventDefault();drop.classList.add('over')}));
  ['dragleave','drop'].forEach(t=>drop.addEventListener(t,e=>{e.preventDefault();drop.classList.remove('over')}));
  drop.addEventListener('drop',e=>{input.files=e.dataTransfer.files;show(input.files[0])});
  input.addEventListener('change',()=>show(input.files[0]));
  document.getElementById('form').addEventListener('submit',()=>{
    document.getElementById('progress').classList.remove('d-none');
    const li=[...document.querySelectorAll('.steps li')];let i=0;
    li[0].classList.add('on');setInterval(()=>{if(i<li.length-1){li[i].className='done';li[++i].className='on'}},500);
  });
}
