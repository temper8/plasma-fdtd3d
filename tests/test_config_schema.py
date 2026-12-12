"""Тесты схемы конфигурации (docs/config-schema.toml) и её производных.

Схема — единый источник допустимых секций, ключей, групп ``[include]`` и
словарей; справочник ``docs/config-schema.md`` генерируется из неё. Здесь
проверяем, что схема самосогласована, покрывает все реальные конфиги и что
справочник не разошёлся со схемой.
"""

import unittest

from plasma_fdtd3d import config, config_schema


class TestSchemaStructure(unittest.TestCase):
    """Структура схемы: группы, run-секции, обязательные секции, словари."""

    def test_groups_match_config(self):
        self.assertEqual(set(config.GROUPS), set(config_schema.groups()))

    def test_output_is_run_section_not_group(self):
        # Группы output/ в связках нет: [output] задаётся прямо в прогоне.
        self.assertNotIn("output", config.GROUPS)
        self.assertIn("output", config.RUN_SECTIONS)

    def test_run_sections_match_config(self):
        self.assertEqual(config.RUN_SECTIONS, config_schema.run_sections())
        self.assertEqual(set(config.RUN_SECTIONS), {"output", "meta"})

    def test_required_sections_match_config(self):
        self.assertEqual(config.REQUIRED_SECTIONS, config_schema.required_sections())

    def test_enums_match_config(self):
        self.assertEqual(config.META_TAGS, frozenset(config_schema.enum("meta_tags")))
        self.assertEqual(
            config.FIELD_COMPONENTS, config_schema.enum("field_components"))
        self.assertEqual(
            config.CONTOUR_LEVEL_KEYS, config_schema.enum("contour_level_keys"))

    def test_every_group_has_section(self):
        # Имя группы совпадает с именем секции TOML.
        for group in config.GROUPS:
            self.assertIn(group, config_schema.sections(), group)


class TestSchemaCoversConfigs(unittest.TestCase):
    """Каждая секция и ключ реальных прогонов описаны в схеме."""

    def test_all_config_keys_are_documented(self):
        schema = config_schema.sections()
        checked = 0
        for name in config.available_configs():
            cfg = config.load_config(name)
            if "__validation__" in cfg:
                # Намеренно некорректный фикстур (например, конфликт профиля).
                continue
            checked += 1
            for section, values in cfg.items():
                self.assertIn(section, schema, f"{name}: секция [{section}]")
                documented = {item["name"] for item in schema[section].get("field", [])}
                for key in values:
                    self.assertIn(
                        key, documented, f"{name}: [{section}].{key}")
        self.assertGreater(checked, 0)


class TestGeneratedDocs(unittest.TestCase):
    """Справочник docs/config-schema.md соответствует схеме."""

    def test_docs_up_to_date(self):
        expected = config_schema.render_markdown()
        actual = config_schema.docs_path().read_text(encoding="utf-8")
        self.assertEqual(
            actual, expected,
            "docs/config-schema.md устарел; перегенерируйте: uv run pfdtd-schema")

    def test_render_is_deterministic(self):
        self.assertEqual(config_schema.render_markdown(),
                         config_schema.render_markdown())

    def test_render_lists_all_sections(self):
        text = config_schema.render_markdown()
        for section in config_schema.sections():
            self.assertIn(f"## `[{section}]`", text)


if __name__ == "__main__":
    unittest.main()
