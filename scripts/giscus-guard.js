'use strict';

/**
 * 把已经有评论的页面固定到原来的 GitHub Discussion。
 *
 * Giscus 默认用页面路径去搜索讨论标题。GitHub 的讨论搜索偶尔会漏掉已有讨论，
 * 这时访客的第一条新评论会再开一条同名讨论，搜索随后命中较新的那条，旧评论就像被删了。
 * 生成站点时读取讨论列表，同一路径如果有多条，保留评论更多的那条（一样多则保留编号更小的）。
 * 还没有讨论的新文章仍按路径匹配，第一条评论可以照常创建。
 * 拉不到完整列表时用主题里保存的名单，生成不会因此失败。
 */

var fs = require('fs');
var https = require('https');
var path = require('path');

var memoryMap = null;

function fetchText(url) {
  return new Promise(function (resolve, reject) {
    var req = https.get(url, {
      headers: {
        'User-Agent': 'yukino-giscus-guard',
        Accept: 'application/vnd.github+json',
        'X-GitHub-Api-Version': '2022-11-28'
      }
    }, function (res) {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        res.resume();
        var next = res.headers.location;
        if (next.indexOf('http') !== 0) next = new URL(next, url).href;
        resolve(fetchText(next));
        return;
      }
      var chunks = [];
      res.on('data', function (chunk) { chunks.push(chunk); });
      res.on('end', function () {
        var body = Buffer.concat(chunks).toString('utf8');
        if (res.statusCode !== 200) {
          reject(new Error('HTTP ' + res.statusCode + ' for ' + url));
          return;
        }
        resolve(body);
      });
    });
    req.setTimeout(10000, function () {
      req.destroy(new Error('timeout'));
    });
    req.on('error', reject);
  });
}

function isPageTerm(title) {
  return title === 'index' || /\/$/.test(title);
}

function toMap(rows) {
  var best = {};
  rows.forEach(function (row) {
    if (!isPageTerm(row.title)) return;
    var current = best[row.title];
    var preferNew = !current
      || row.comments > current.comments
      || (row.comments === current.comments && row.number < current.number);
    if (preferNew) best[row.title] = row;
  });

  var map = {};
  Object.keys(best).sort().forEach(function (title) {
    var number = best[title].number;
    map[title] = number;
    try {
      var decoded = decodeURIComponent(title);
      if (decoded !== title && map[decoded] == null) map[decoded] = number;
    } catch (err) {
      /* 标题不是合法的百分号编码时，只保留原标题。 */
    }
  });
  return map;
}

async function fetchRows(repo) {
  var rows = [];
  for (var page = 1; page <= 10; page++) {
    var url = 'https://api.github.com/repos/' + repo + '/discussions?per_page=100&page=' + page;
    var data = JSON.parse(await fetchText(url));
    if (!Array.isArray(data)) {
      throw new Error(data && data.message ? data.message : 'unexpected discussions response');
    }
    data.forEach(function (item) {
      rows.push({
        number: item.number,
        comments: typeof item.comments === 'number' ? item.comments : 0,
        title: item.title || ''
      });
    });
    if (data.length < 100) break;
  }
  if (!rows.length) throw new Error('discussion list was empty');
  return rows;
}

function readFallback(themeDir) {
  try {
    return JSON.parse(fs.readFileSync(path.join(themeDir, 'giscus-canonical.json'), 'utf8'));
  } catch (err) {
    return {};
  }
}

function pathTerm(urlPath) {
  var value = String(urlPath || '').split('#')[0].split('?')[0];
  try {
    value = decodeURI(value);
  } catch (err) {
    /* 保持原样。 */
  }
  if (value.charAt(0) !== '/') value = '/' + value;
  value = value.replace(/index\.html$/, '');
  if (value.length < 2) return 'index';
  return value.substring(1).replace(/\.[A-Za-z0-9]+$/, '');
}

function encodedTerm(term) {
  return term.split('/').map(function (part) {
    try {
      return encodeURIComponent(decodeURIComponent(part));
    } catch (err) {
      return encodeURIComponent(part);
    }
  }).join('/');
}

function lookup(map, term) {
  if (!map || !term) return '';
  if (map[term]) return String(map[term]);
  var encoded = encodedTerm(term);
  if (map[encoded]) return String(map[encoded]);
  try {
    var decoded = decodeURIComponent(term);
    if (map[decoded]) return String(map[decoded]);
  } catch (err) {
    /* 不是百分号编码。 */
  }
  return '';
}

function uniqueCount(map) {
  var seen = {};
  var count = 0;
  Object.keys(map || {}).forEach(function (key) {
    var number = String(map[key]);
    if (seen[number]) return;
    seen[number] = true;
    count++;
  });
  return count;
}

if (typeof hexo !== 'undefined') {
  hexo.extend.filter.register('before_generate', function () {
    var ctx = this;
    if (memoryMap) {
      ctx.config.giscus_canonical = memoryMap;
      return;
    }

    var repo = (ctx.theme.config.giscus && ctx.theme.config.giscus.repo)
      || 'YukinoshitaSherry/yukinoshitasherry.github.io';
    var fallback = readFallback(ctx.theme_dir);

    return fetchRows(repo).then(function (rows) {
      var fresh = toMap(rows);
      if (uniqueCount(fresh) < uniqueCount(fallback)) {
        memoryMap = fallback;
        ctx.log.warn('Giscus: refreshed list is smaller than the saved map; keeping the saved map');
      } else {
        memoryMap = fresh;
      }
      ctx.config.giscus_canonical = memoryMap;
      ctx.log.info('Giscus: pinned %d existing discussions', uniqueCount(memoryMap));
    }).catch(function (err) {
      memoryMap = fallback;
      ctx.config.giscus_canonical = memoryMap;
      ctx.log.warn('Giscus: could not refresh discussion list (%s); using saved map', err.message);
    });
  });

  hexo.extend.helper.register('giscus_number_for', function (page) {
    page = page || {};
    if (page.giscus_number) return String(page.giscus_number);
    var href = page.path || 'index.html';
    try {
      href = this.url_for(page.path || 'index.html');
    } catch (err) {
      href = '/' + (page.path || '');
    }
    return lookup(this.config.giscus_canonical || {}, pathTerm(href));
  });
}

if (require.main === module) {
  var out = path.join(__dirname, '..', 'themes', 'typography', 'giscus-canonical.json');
  fetchRows('YukinoshitaSherry/yukinoshitasherry.github.io').then(function (rows) {
    var map = toMap(rows);
    fs.writeFileSync(out, JSON.stringify(map, null, 2) + '\n');
    console.log('wrote ' + uniqueCount(map) + ' discussions');
    console.log('Leetcode100/ -> ' + map['Leetcode100/']);
  }).catch(function (err) {
    console.error(err);
    process.exit(1);
  });
}
