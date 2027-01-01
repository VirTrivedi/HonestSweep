(function(){
function parse(el){return JSON.parse(el.textContent)}
document.querySelectorAll('div.paged').forEach(function(box){
  var table=box.querySelector('table.t'),tb=table.tBodies[0],info=box.querySelector('.pinfo');
  var pages=[].slice.call(box.querySelectorAll('script[type="application/json"]'));
  var size=parseInt(box.dataset.pageSize,10)||200,total=parseInt(box.dataset.total,10)||0;
  var cur=0,all=null,sortCol=-1,sortDir=1;
  function rowsOf(p){return all?all.slice(p*size,(p+1)*size):parse(pages[p])}
  function show(p){
    var n=Math.max(1,Math.ceil(total/size));cur=Math.min(Math.max(p,0),n-1);
    var rows=rowsOf(cur);tb.textContent='';
    rows.forEach(function(r){var tr=document.createElement('tr');tr.className=r[0]?'fail':'';
      for(var i=1;i<r.length;i++){var td=document.createElement('td');td.textContent=r[i];tr.appendChild(td)}
      tb.appendChild(tr)});
    info.textContent='page '+(cur+1)+' of '+n+' ('+total+' rows)';
  }
  function load(){if(!all){all=[];pages.forEach(function(e){all=all.concat(parse(e))})}}
  box.querySelector('.prev').addEventListener('click',function(){show(cur-1)});
  box.querySelector('.next').addEventListener('click',function(){show(cur+1)});
  table.tHead.querySelectorAll('th').forEach(function(th,i){th.addEventListener('click',function(){
    load();sortDir=(sortCol===i)?-sortDir:1;sortCol=i;
    all.sort(function(a,b){var x=a[i+1],y=b[i+1],nx=parseFloat(x),ny=parseFloat(y);
      return (isNaN(nx)||isNaN(ny)?String(x).localeCompare(String(y)):nx-ny)*sortDir});
    show(0)})});
  box.querySelector('.pager').hidden=false;
  show(0);
});
})();
