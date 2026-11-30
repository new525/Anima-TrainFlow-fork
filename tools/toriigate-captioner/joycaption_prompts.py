"""JoyCaption Beta One's prompts, copied unchanged from the model author's demo
(https://huggingface.co/spaces/fancyfeast/joy-caption-beta-one, app.py: CAPTION_TYPE_MAP and NAME_OPTION; the same
prompts are listed in https://github.com/fpgaminer/joycaption, "How to Prompt JoyCaption").

Each caption type has three wordings: [no length given, "{word_count}" words, a "{length}" such as "short"].
The model card warns that Beta One "is not a general instruction follower": these are the prompts it was trained on."""

SYSTEM_PROMPT = "You are a helpful image captioner."     # the model card's example
TEMPERATURE, TOP_P, MAX_TOKENS = 0.6, 0.9, 512            # the model card's example and the demo's defaults
LENGTHS = ["any", "very short", "short", "medium-length", "long", "very long"]   # the demo's choices; or a word count
NAME_OPTION = 'If there is a person/character in the image you must refer to them as {name}.'

PROMPTS = {
    'straightforward': [   # Straightforward
        "Write a straightforward caption for this image. Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with “This image is…” or similar phrasing.",
        "Write a straightforward caption for this image within {word_count} words. Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with “This image is…” or similar phrasing.",
        "Write a {length} straightforward caption for this image. Begin with the main subject and medium. Mention pivotal elements—people, objects, scenery—using confident, definite language. Focus on concrete details like color, shape, texture, and spatial relationships. Show how elements interact. Omit mood and speculative wording. If text is present, quote it exactly. Note any watermarks, signatures, or compression artifacts. Never mention what's absent, resolution, or unobservable details. Vary your sentence structure and keep the description concise, without starting with “This image is…” or similar phrasing.",
    ],
    'descriptive': [   # Descriptive
        'Write a detailed description for this image.',
        'Write a detailed description for this image in {word_count} words or less.',
        'Write a {length} detailed description for this image.',
    ],
    'descriptive-casual': [   # Descriptive (Casual)
        'Write a descriptive caption for this image in a casual tone.',
        'Write a descriptive caption for this image in a casual tone within {word_count} words.',
        'Write a {length} descriptive caption for this image in a casual tone.',
    ],
    'sd-prompt': [   # Stable Diffusion Prompt
        'Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.',
        'Output a stable diffusion prompt that is indistinguishable from a real stable diffusion prompt. {word_count} words or less.',
        'Output a {length} stable diffusion prompt that is indistinguishable from a real stable diffusion prompt.',
    ],
    'danbooru-tags': [   # Danbooru tag list
        'Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru syntax. No extra text.',
        'Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru syntax. No extra text. {word_count} words or less.',
        'Generate only comma-separated Danbooru tags (lowercase_underscores). Strict order: `artist:`, `copyright:`, `character:`, `meta:`, then general tags. Include counts (1girl), appearance, clothing, accessories, pose, expression, actions, background. Use precise Danbooru syntax. No extra text. {length} length.',
    ],
    'booru-like-tags': [   # Booru-like tag list
        'Write a list of Booru-like tags for this image.',
        'Write a list of Booru-like tags for this image within {word_count} words.',
        'Write a {length} list of Booru-like tags for this image.',
    ],
}
