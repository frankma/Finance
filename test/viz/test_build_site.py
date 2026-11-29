import os
import re
from tempfile import TemporaryDirectory
from unittest import TestCase

from viz.build_site import PROJECTS, SECTIONS, TEMPLATE, Project, add_home_link, build, front_page, single_page

__author__ = 'frank.ma'


def read(path: str) -> str:
    with open(path, encoding='utf-8') as f:
        return f.read()


class TestBuildSite(TestCase):
    def test_the_site(self):
        # a front page at the root linking every project, and each project in its own folder under the base
        with TemporaryDirectory() as folder:
            out = os.path.join(folder, 'site')
            build(out, '/Finance/')
            front = read(os.path.join(out, 'index.html'))
            self.assertNotIn('/*__THEME__*/', front)
            self.assertNotIn('<!--__PROJECTS__-->', front)
            for p in PROJECTS:
                self.assertTrue(os.path.exists(os.path.join(out, p.slug, 'index.html')), p.slug)
                self.assertIn('href="%s/"' % p.slug, front, 'linked relative to the front page.')
                self.assertIn(p.title, front)
            self.assertEqual(re.findall(r'href="/[^"]*"', front), [], 'no link leaves the site base.')
            lobby = read(os.path.join(out, 'card-games', 'index.html'))
            self.assertIn('<base href="/Finance/card-games/">', lobby)
            self.assertNotIn('All projects</a><a', lobby, 'the link home is no longer in the nav row of the games.')
            # every page of every project: one link home, at the top of its column
            pages = [os.path.join(dp, f) for dp, _, fs in os.walk(out) for f in fs if f == 'index.html' and dp != out]
            self.assertGreater(len(pages), 8)
            for path in pages:
                text = read(path)
                self.assertEqual(text.count('class="site-home"'), 1, path)
                self.assertIn('<div class="wrap">\n  <nav class="site-home"', text, path)
                self.assertIn('<a href="/Finance/" style="color: var(--muted);">All projects</a>', text, path)
            self.assertTrue(os.path.exists(os.path.join(out, 'card-games', 'static', 'cardgames.zip')))
            self.assertTrue(os.path.exists(os.path.join(out, '.nojekyll')))

    def test_the_front_page_lists_projects_by_section(self):
        # like the Sandbox site: one section per area, labelled in the margin with a beni square and a line on what
        # it holds; each project's title is its link in, with no separate Play or Open button
        front = front_page(PROJECTS)
        sections = list(dict.fromkeys(p.section for p in PROJECTS))
        self.assertEqual(sections, ['Games', 'Volatility'])
        blocks = re.findall(r'<section aria-labelledby="([^"]+)">(.*?)</section>', front, re.S)
        self.assertEqual(len(blocks), len(sections))
        for name, (anchor, block) in zip(sections, blocks):
            self.assertIn('<span class="mark" id="%s">%s</span>' % (anchor, name), block)
            self.assertIn('<p>%s</p>' % SECTIONS[name], block, 'each section says what it holds.')
            for p in PROJECTS:
                link = '<h3><a href="%s/">%s</a></h3>' % (p.slug, p.title)
                self.assertEqual(link in block, p.section == name, p.slug)
        self.assertNotIn('class="enter"', front)
        self.assertIsNone(re.search(r'>(Play|Open)</a>', front), 'the title is the way in.')

    def test_the_front_page_headline_is_the_theme_size(self):
        # the same headline size as on Sandbox, the theme's own; it puts this short page over the 10% beni budget,
        # an exception chosen over a smaller title
        with open(TEMPLATE, encoding='utf-8') as f:
            self.assertIsNone(re.search(r'h1 \{[^}]*font-size', f.read()), 'the front page sets no headline size.')

    def test_sections_keep_the_order_they_first_appear_in(self):
        page = single_page(__file__)
        projects = [Project('a', 'Games', 'A', '', page), Project('b', 'Volatility', 'B', '', page),
                    Project('c', 'Games', 'C', '', page)]
        front = front_page(projects)
        self.assertLess(front.index('href="c/"'), front.index('id="volatility"'), 'c joins the Games section.')
        self.assertEqual(front.count('<section'), 2)

    def test_projects_need_their_own_folders(self):
        page = single_page(__file__)
        with TemporaryDirectory() as folder:
            for slugs in (['a', 'a'], ['Upper'], ['a/b']):
                with self.assertRaises(ValueError):
                    build(folder, '/', [Project(s, '', '', '', page) for s in slugs])
            with self.assertRaises(ValueError):
                build(folder, 'Finance')

    def test_the_link_home_needs_one_column(self):
        self.assertIn('All projects', add_home_link('<body><div class="wrap"></div></body>', '/'))
        for page in ('<body></body>', '<div class="wrap"></div><div class="wrap"></div>'):
            with self.assertRaises(ValueError):
                add_home_link(page, '/')
