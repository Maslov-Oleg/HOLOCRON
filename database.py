# database.py
import sqlite3
from typing import Dict, Any, Optional, List, Tuple


class TelegramCompanyDB:
    def __init__(self, db_name='company_database.db'):
        self.db_name = db_name
        self.conn = None
        self.cursor = None

    def connect(self):
        """Подключение к базе данных"""
        if self.conn is None:
            self.conn = sqlite3.connect(self.db_name, check_same_thread=False)
            self.cursor = self.conn.cursor()
            self.conn.execute("PRAGMA foreign_keys = ON")
        return self.conn

    def close(self):
        """Закрытие соединения с базой данных"""
        if self.conn:
            self.conn.close()
            self.conn = None
            self.cursor = None

    def initialize_database(self):
        """Инициализация таблиц (если их нет)"""
        self.connect()

        # Таблица компаний
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS companies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id INTEGER NOT NULL UNIQUE,
            name TEXT NOT NULL
        )
        ''')

        # Таблица подразделений
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS departments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            FOREIGN KEY (company_id) REFERENCES companies(id) ON DELETE CASCADE
        )
        ''')

        # Таблица ролей (ака, должностей)
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS roles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            department_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE CASCADE
        )
        ''')

        # Таблица пользователей
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL UNIQUE,
            company_id INTEGER NOT NULL,
            department_id INTEGER NOT NULL,
            role_id INTEGER NOT NULL,
            full_name TEXT DEFAULT NULL,
            password TEXT DEFAULT NULL,
            FOREIGN KEY (company_id) REFERENCES companies(id) ON DELETE CASCADE,
            FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE CASCADE,
            FOREIGN KEY (role_id) REFERENCES roles(id) ON DELETE CASCADE
        )
        ''')

        # Таблица документов
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            company_id INTEGER NOT NULL,
            file_path TEXT NOT NULL,
            file_name TEXT NOT NULL,
            upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
            FOREIGN KEY (company_id) REFERENCES companies(id) ON DELETE CASCADE
        )
        ''')

        # Таблица инвайтов
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS invites (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            token TEXT UNIQUE NOT NULL,
            company_id INTEGER NOT NULL,
            department_id INTEGER NOT NULL,
            role_id INTEGER NOT NULL,
            created_by INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            used_by INTEGER DEFAULT NULL,
            used_at TIMESTAMP DEFAULT NULL,
            is_active BOOLEAN DEFAULT 1,
            FOREIGN KEY (company_id) REFERENCES companies(id) ON DELETE CASCADE,
            FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE CASCADE,
            FOREIGN KEY (role_id) REFERENCES roles(id) ON DELETE CASCADE
        )
        ''')

        self.conn.commit()

    def save_telegram_company(self, user_data: Dict[str, Any]) -> Optional[int]:
        """Сохранение компании из телеграмма в базу данных"""
        try:
            self.connect()

            owner_id = user_data["user_id"]
            company_name = user_data["company_name"]
            departments_dict = user_data.get("departments", {})
            documents = user_data.get("documents", [])
            full_name = user_data.get("full_name", None)
            password = user_data.get("password", None)

            # 1. Создание компании
            self.cursor.execute(
                "INSERT INTO companies (owner_id, name) VALUES (?, ?)",
                (owner_id, company_name.lower())
            )
            company_id = self.cursor.lastrowid

            # 2. Создание универсального отдела "администрация" с должностью "админ"
            self.cursor.execute(
                "INSERT INTO departments (company_id, name) VALUES (?, ?)",
                (company_id, "администрация")
            )
            admin_dept_id = self.cursor.lastrowid

            self.cursor.execute(
                "INSERT INTO roles (department_id, name) VALUES (?, ?)",
                (admin_dept_id, "админ")
            )
            admin_role_id = self.cursor.lastrowid

            # 3. Добавляем владельца как пользователя
            self.cursor.execute(
                """INSERT INTO users (user_id, company_id, department_id, role_id, full_name, password) 
                VALUES (?, ?, ?, ?, ?, ?)""",
                (owner_id, company_id, admin_dept_id, admin_role_id, full_name, password)
            )

            # 4. Создаем дополнительные отделы и роли из словаря
            for dept_name, roles_list in departments_dict.items():
                dept_name_lower = dept_name.lower()

                self.cursor.execute(
                    "INSERT INTO departments (company_id, name) VALUES (?, ?)",
                    (company_id, dept_name_lower)
                )
                dept_id = self.cursor.lastrowid

                for role_name in roles_list:
                    role_name_lower = role_name.lower()
                    self.cursor.execute(
                        "INSERT INTO roles (department_id, name) VALUES (?, ?)",
                        (dept_id, role_name_lower)
                    )

            # 5. Сохраняем документы
            for doc_path in documents:
                if doc_path:  # проверка наличия пути
                    file_name = doc_path.split('/')[-1]
                    self.cursor.execute(
                        """INSERT INTO documents (user_id, company_id, file_path, file_name) 
                        VALUES (?, ?, ?, ?)""",
                        (owner_id, company_id, doc_path, file_name)
                    )

            self.conn.commit()
            print(f"[DB] Компания '{company_name}' сохранена в БД, ID: {company_id}")
            return company_id

        except Exception as e:
            print(f"[DB] Ошибка при сохранении компании: {e}")
            if self.conn:
                self.conn.rollback()
            return None

    # Метод для обновления ФИО пользователя
    def update_user_full_name(self, user_id: int, full_name: str) -> bool:
        """Обновление ФИО пользователя"""
        try:
            self.connect()
            self.cursor.execute(
                "UPDATE users SET full_name = ? WHERE user_id = ?",
                (full_name, user_id)
            )
            self.conn.commit()
            print(f"[DB] Обновлено ФИО для пользователя {user_id}: {full_name}")
            return True
        except Exception as e:
            print(f"[DB] Ошибка при обновлении ФИО: {e}")
            if self.conn:
                self.conn.rollback()
            return False

    # Метод для обновления пароля пользователя
    def update_user_password(self, user_id: int, password: str) -> bool:
        """Обновление пароля пользователя"""
        try:
            self.connect()
            self.cursor.execute(
                "UPDATE users SET password = ? WHERE user_id = ?",
                (password, user_id)
            )
            self.conn.commit()
            print(f"[DB] Обновлен пароль для пользователя {user_id}")
            return True
        except Exception as e:
            print(f"[DB] Ошибка при обновлении пароля: {e}")
            if self.conn:
                self.conn.rollback()
            return False

    # Регистрация пользователя по приглашению без пароля
    def register_user_by_invite(self, user_id: int, token: str) -> Optional[Tuple[int, str, str]]:
        """Регистрация пользователя по токену (без ФИО и пароля)"""
        try:
            self.connect()

            # Проверяем, существует ли приглашение и не использовано ли оно
            query = '''
            SELECT 
                i.id, i.company_id, i.department_id, i.role_id, i.used_by,
                d.name as dept_name, r.name as role_name, c.name as company_name
            FROM invites i
            JOIN departments d ON i.department_id = d.id
            JOIN roles r ON i.role_id = r.id
            JOIN companies c ON i.company_id = c.id
            WHERE i.token = ? AND i.is_active = 1
            '''
            self.cursor.execute(query, (token,))
            invite = self.cursor.fetchone()

            if not invite:
                print(f"[DB] Приглашение не найдено или неактивно: {token}")
                return None

            invite_id, company_id, department_id, role_id, used_by, dept_name, role_name, company_name = invite

            if used_by is not None:
                print(f"[DB] Приглашение уже использовано: {token}")
                return None

            # Проверяем, не зарегистрирован ли уже пользователь
            self.cursor.execute(
                "SELECT COUNT(*) FROM users WHERE user_id = ?",
                (user_id,)
            )
            if self.cursor.fetchone()[0] > 0:
                print(f"[DB] Пользователь {user_id} уже зарегистрирован")
                return None

            # Помечаем приглашение как использованное
            self.cursor.execute('''
                UPDATE invites 
                SET used_by = ?, used_at = CURRENT_TIMESTAMP 
                WHERE id = ?
            ''', (user_id, invite_id))

            # Регистрируем пользователя без ФИО и пароля
            self.cursor.execute('''
                INSERT INTO users (user_id, company_id, department_id, role_id, full_name, password)
                VALUES (?, ?, ?, ?, NULL, NULL)
            ''', (user_id, company_id, department_id, role_id))

            self.conn.commit()
            print(f"[DB] Пользователь {user_id} временно зарегистрирован по приглашению {token}")

            return company_id, company_name, f"{dept_name} - {role_name}"

        except Exception as e:
            print(f"[DB] Ошибка при регистрации пользователя по приглашению: {e}")
            if self.conn:
                self.conn.rollback()
            return None

    def get_company_by_owner(self, owner_id: int) -> Optional[Tuple[int, str]]:
        """Получение компании по ID владельца"""
        try:
            self.connect()
            self.cursor.execute(
                "SELECT id, name FROM companies WHERE owner_id = ?",
                (owner_id,)
            )
            result = self.cursor.fetchone()
            return result
        except Exception as e:
            print(f"[DB] Ошибка при получении компании: {e}")
            return None

    def get_user_full_info(self, user_id: int) -> Optional[Tuple]:
        """Получение полной информации о пользователе"""
        try:
            self.connect()
            query = '''
            SELECT 
                u.user_id,
                c.name as company_name,
                d.name as department_name,
                r.name as role_name,
                u.full_name,
                u.password
            FROM users u
            JOIN companies c ON u.company_id = c.id
            JOIN departments d ON u.department_id = d.id
            JOIN roles r ON u.role_id = r.id
            WHERE u.user_id = ?
            '''
            self.cursor.execute(query, (user_id,))
            return self.cursor.fetchone()
        except Exception as e:
            print(f"[DB] Ошибка при получении полной информации о пользователе: {e}")
            return None

    def delete_user_company(self, user_id: int) -> bool:
        """Удаление компании пользователя из БД"""
        try:
            self.connect()

            self.cursor.execute(
                "DELETE FROM companies WHERE owner_id = ?",
                (user_id,)
            )

            self.conn.commit()
            print(f"[DB] Удалена компания пользователя {user_id}")
            return True

        except Exception as e:
            print(f"[DB] Ошибка при удалении компании пользователя: {e}")
            if self.conn:
                self.conn.rollback()
            return False

    def create_invite(self, token: str, company_id: int, department_id: int,
                      role_id: int, created_by: int) -> bool:
        """Создание новой пригласительной ссылки"""
        try:
            self.connect()
            self.cursor.execute('''
                INSERT INTO invites (token, company_id, department_id, role_id, created_by)
                VALUES (?, ?, ?, ?, ?)
            ''', (token, company_id, department_id, role_id, created_by))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"[DB] Ошибка при создании приглашения: {e}")
            if self.conn:
                self.conn.rollback()
            return False

    def get_invite_by_token(self, token: str) -> Optional[Tuple]:
        """Получение информации о приглашении по токену"""
        try:
            self.connect()
            query = '''
            SELECT 
                i.id, i.token, i.company_id, i.department_id, i.role_id,
                i.created_by, i.created_at, i.used_by, i.used_at, i.is_active,
                d.name as department_name, r.name as role_name, c.name as company_name
            FROM invites i
            JOIN departments d ON i.department_id = d.id
            JOIN roles r ON i.role_id = r.id
            JOIN companies c ON i.company_id = c.id
            WHERE i.token = ?
            '''
            self.cursor.execute(query, (token,))
            return self.cursor.fetchone()
        except Exception as e:
            print(f"[DB] Ошибка при получении приглашения: {e}")
            return None

    def use_invite(self, token: str, user_id: int, full_name: str = None, password: str = None) -> bool:
        """Использование приглашения (регистрация пользователя) с ФИО и паролем"""
        try:
            self.connect()

            # Проверяем, существует ли приглашение и не использовано ли оно
            query = '''
            SELECT 
                id, company_id, department_id, role_id, used_by
            FROM invites 
            WHERE token = ? AND is_active = 1
            '''
            self.cursor.execute(query, (token,))
            invite = self.cursor.fetchone()

            if not invite:
                print(f"[DB] Приглашение не найдено или неактивно: {token}")
                return False

            invite_id, company_id, department_id, role_id, used_by = invite

            if used_by is not None:
                print(f"[DB] Приглашение уже использовано: {token}")
                return False

            # Проверяем, не зарегистрирован ли уже пользователь
            self.cursor.execute(
                "SELECT COUNT(*) FROM users WHERE user_id = ?",
                (user_id,)
            )
            if self.cursor.fetchone()[0] > 0:
                print(f"[DB] Пользователь {user_id} уже зарегистрирован")
                return False

            # Помечаем приглашение как использованное
            self.cursor.execute('''
                UPDATE invites 
                SET used_by = ?, used_at = CURRENT_TIMESTAMP 
                WHERE id = ?
            ''', (user_id, invite_id))

            # Регистрируем пользователя с ФИО и паролем
            self.cursor.execute('''
                INSERT INTO users (user_id, company_id, department_id, role_id, full_name, password)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (user_id, company_id, department_id, role_id, full_name, password))

            self.conn.commit()
            print(f"[DB] Пользователь {user_id} зарегистрирован по приглашению {token}")
            return True

        except Exception as e:
            print(f"[DB] Ошибка при использовании приглашения: {e}")
            if self.conn:
                self.conn.rollback()
            return False

    def get_user_invites(self, user_id: int) -> List[Tuple]:
        """Получение всех приглашений, созданных пользователем"""
        try:
            self.connect()
            query = '''
            SELECT 
                i.token, i.created_at, i.used_by, i.used_at,
                d.name as department_name, r.name as role_name,
                CASE WHEN i.used_by IS NULL THEN 'Активна' ELSE 'Использована' END as status
            FROM invites i
            JOIN departments d ON i.department_id = d.id
            JOIN roles r ON i.role_id = r.id
            WHERE i.created_by = ?
            ORDER BY i.created_at DESC
            '''
            self.cursor.execute(query, (user_id,))
            return self.cursor.fetchall()
        except Exception as e:
            print(f"[DB] Ошибка при получении приглашений пользователя: {e}")
            return []

    def get_company_structure(self, company_id: int) -> List[Tuple]:
        """Получение структуры компании (отделы и роли)"""
        try:
            self.connect()
            query = '''
            SELECT 
                d.id as dept_id, d.name as dept_name,
                r.id as role_id, r.name as role_name
            FROM departments d
            LEFT JOIN roles r ON d.id = r.department_id
            WHERE d.company_id = ? AND d.name != 'администрация'
            ORDER BY d.name, r.name
            '''
            self.cursor.execute(query, (company_id,))
            return self.cursor.fetchall()
        except Exception as e:
            print(f"[DB] Ошибка при получении структуры компании: {e}")
            return []

    def get_user_company_id(self, user_id: int) -> Optional[int]:
        """Получение ID компании пользователя"""
        try:
            self.connect()
            self.cursor.execute(
                "SELECT company_id FROM users WHERE user_id = ?",
                (user_id,)
            )
            result = self.cursor.fetchone()
            return result[0] if result else None
        except Exception as e:
            print(f"[DB] Ошибка при получении ID компании пользователя: {e}")
            return None

    def get_company_departments(self, company_id: int) -> List[Tuple[int, str]]:
        """Получение всех отделов компании (кроме администрации)"""
        try:
            self.connect()
            self.cursor.execute('''
                SELECT id, name FROM departments 
                WHERE company_id = ? AND name != 'администрация'
                ORDER BY name
            ''', (company_id,))
            return self.cursor.fetchall()
        except Exception as e:
            print(f"[DB] Ошибка при получении отделов компании: {e}")
            return []

    def get_department_roles(self, department_id: int) -> List[Tuple[int, str]]:
        """Получение всех ролей в отделе"""
        try:
            self.connect()
            self.cursor.execute('''
                SELECT id, name FROM roles 
                WHERE department_id = ?
                ORDER BY name
            ''', (department_id,))
            return self.cursor.fetchall()
        except Exception as e:
            print(f"[DB] Ошибка при получении ролей отдела: {e}")
            return []

    def is_company_owner(self, user_id: int) -> bool:
        """Проверка, является ли пользователь владельцем компании"""
        try:
            self.connect()
            self.cursor.execute(
                "SELECT COUNT(*) FROM companies WHERE owner_id = ?",
                (user_id,)
            )
            result = self.cursor.fetchone()
            return result[0] > 0 if result else False
        except Exception as e:
            print(f"[DB] Ошибка при проверке владельца компании: {e}")
            return False

    def validate_invite_token(self, token: str) -> Tuple[bool, Optional[str]]:
        """Проверка валидности токена приглашения"""
        try:
            self.connect()
            query = '''
            SELECT 
                id, used_by, is_active,
                d.name as department_name,
                r.name as role_name
            FROM invites i
            JOIN departments d ON i.department_id = d.id
            JOIN roles r ON i.role_id = r.id
            WHERE i.token = ?
            '''
            self.cursor.execute(query, (token,))
            invite = self.cursor.fetchone()

            if not invite:
                return False, "Токен не найден"

            invite_id, used_by, is_active, dept_name, role_name = invite

            if not is_active:
                return False, "Приглашение отозвано"

            if used_by is not None:
                return False, f"Приглашение уже использовано пользователем {used_by}"

            return True, f"Приглашение действительно: {role_name} в {dept_name}"

        except Exception as e:
            print(f"[DB] Ошибка при проверке токена: {e}")
            return False, f"Ошибка проверки: {str(e)}"

    def has_user_registration_data(self, user_id: int) -> Tuple[bool, bool]:
        """Проверка, есть ли у пользователя ФИО и пароль"""
        try:
            self.connect()
            query = '''
            SELECT full_name, password FROM users WHERE user_id = ?
            '''
            self.cursor.execute(query, (user_id,))
            result = self.cursor.fetchone()

            if not result:
                return False, False

            full_name, password = result
            has_full_name = full_name is not None and len(str(full_name).strip()) > 0
            has_password = password is not None and len(str(password).strip()) > 0

            return has_full_name, has_password

        except Exception as e:
            print(f"[DB] Ошибка при проверке данных пользователя: {e}")
            return False, False
