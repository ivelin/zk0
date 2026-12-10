# Map custom front matter `og_image` (and the site default) onto
# jekyll-seo-tag's `image` so each page emits one og:image and a large-image card.
# Mutate payload["page"] because Renderer snapshots the page into the Liquid
# payload before :pre_render hooks run.
def zk0_assign_seo_image(page, payload)
  return unless page.respond_to?(:data)

  og = page.data["og_image"]
  fallback = page.data["image"] || page.site.config["og_image"] || page.site.config["image"]
  chosen = og.to_s.strip.empty? ? fallback : og
  return if chosen.to_s.strip.empty?

  page.data["image"] = chosen
  liquid_page = payload["page"] if payload.respond_to?(:[])
  liquid_page["image"] = chosen if liquid_page.respond_to?(:[]=)
end

Jekyll::Hooks.register :pages, :pre_render do |page, payload|
  zk0_assign_seo_image(page, payload)
end

Jekyll::Hooks.register :documents, :pre_render do |page, payload|
  zk0_assign_seo_image(page, payload)
end
